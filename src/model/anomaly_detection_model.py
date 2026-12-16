# importiamo i pacchetti che ci servono
import os
from datetime import datetime
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    precision_recall_curve
)
import matplotlib
matplotlib.use("Agg")

from .vae import VAE


class AnomalyDetection:
    #definiamo il metodo costruttore
    def __init__(self, X, X_normal, y, input_dim, latent_dim, type=None):
        self.X = X
        self.X_normal = X_normal
        self.y = y
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.type = type
        # Device
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        print("Device:", self.device)

        # Modello e soglia: valorizzati da train()
        self.model = None
        self.threshold = None

        # Indici dei campioni normali usati per il training (valorizzato
        # da train()): serve per escludere questi campioni da qualunque
        # valutazione successiva (test/calibrazione), evitando di misurare
        # le performance su dati che il modello ha già visto
        self.train_normal_idx = None

        # Statistiche (media e covarianza inversa) dell'anomaly score
        # arricchito, fittate da train() SOLO sul traffico normale di
        # validazione. Servono a compute_reconstruction_errors() per
        # calcolare la distanza di Mahalanobis: restano None finché
        # train() non viene chiamato.
        self._score_mean_ = None
        self._score_cov_inv_ = None

    #calcola le 3 componenti dell'anomaly score arricchito per un batch
    #(nessuna label coinvolta: solo output del modello sul dato in input)
    def _compute_score_features(self, model, X_tensor):
        model.eval()
        with torch.no_grad():
            reconstructed, mu, logvar = model(X_tensor)
            squared_errors = (X_tensor - reconstructed) ** 2

            # 1) errore di ricostruzione medio: anomalie "diffuse" su
            #    più feature
            mse = torch.mean(squared_errors, dim=1)

            # 2) errore di ricostruzione massimo: anomalie "localizzate"
            #    su una singola feature, che annegherebbero nella media
            #    se le altre feature fossero ricostruite bene
            max_error = torch.max(squared_errors, dim=1).values

            # 3) divergenza KL per campione tra q(z|x) e il prior N(0,I):
            #    quanto la codifica latente del campione è "atipica",
            #    anche a parità di qualità della ricostruzione
            kl = -0.5 * torch.sum(
                1 + logvar - mu.pow(2) - logvar.exp(), dim=1
            )

            features = torch.stack([mse, max_error, kl], dim=1)

        return features.cpu().numpy()

    #distanza di Mahalanobis rispetto alla distribuzione del traffico
    #normale (media e covarianza inversa fittate in train())
    def _mahalanobis(self, features):
        if self._score_mean_ is None or self._score_cov_inv_ is None:
            raise RuntimeError(
                "Le statistiche dell'anomaly score non sono ancora state "
                "fittate: chiama train() prima di calcolare qualunque score."
            )
        diff = features - self._score_mean_
        return np.sqrt(np.einsum("ni,ij,nj->n", diff, self._score_cov_inv_, diff))

    #calcola l'anomaly score arricchito per un intero dataframe (helper
    #condiviso tra test() e calibrate_threshold_pr())
    def compute_reconstruction_errors(self, model, X_df):
        """
        Anomaly score arricchito, calcolato SENZA MAI usare le label di
        anomalia (resta un metodo interamente unsupervised): combina tre
        segnali via distanza di Mahalanobis, con media e covarianza
        stimate SOLO sul traffico normale di validazione (mai visto in
        training, fittate una volta in train()):

        1) errore di ricostruzione medio (MSE su tutte le feature)
        2) errore di ricostruzione massimo (feature peggio ricostruita)
        3) divergenza KL per campione tra q(z|x) e il prior N(0, I)

        Un singolo scalare (l'MSE medio) confonde facilmente normale e
        anomalia quando l'errore si concentra su poche feature o quando
        il problema è nella codifica latente più che nella ricostruzione
        pura: combinando le tre componenti in un unico score via
        Mahalanobis, la separazione tra le due classi è tipicamente più
        netta rispetto al solo MSE medio.

        Le label vengono usate solo DOPO che questo score è stato
        calcolato, per scegliere la soglia (calibrate_threshold_pr) o per
        misurare le performance (test/evaluate) — mai per costruire lo
        score in sé.
        """
        model.eval()
        X_tensor = torch.tensor(X_df.values, dtype=torch.float32).to(self.device)
        features = self._compute_score_features(model, X_tensor)
        return self._mahalanobis(features)

    #trova la soglia che massimizza la F-beta usando precision_recall_curve
    #(a differenza di threshold_compute, questo metodo USA le label di anomalia:
    #è quindi una calibrazione supervisionata, da fare su uno split dedicato,
    #mai sullo stesso insieme su cui poi si misurano le performance finali)
    @staticmethod
    def find_best_threshold_pr(y_true, scores, beta=1.0, min_precision=None,
                                metric="f_beta"):
        """
        y_true: array 0/1 (0=normale, 1=anomalia)
        scores: errori di ricostruzione (più alto = più anomalo)
        beta: peso del recall rispetto alla precision nella F-beta
              (beta=1 -> F1, beta=2 -> pesa il recall 4x più della precision,
              utile in anomaly detection dove un falso negativo costa di più
              di un falso positivo). Usato solo se metric="f_beta".
        min_precision: se impostato, scarta le soglie che non garantiscono
                       almeno questa precision (della classe anomalia) prima
                       di massimizzare la metrica scelta.
        metric: quale grandezza massimizzare per scegliere la soglia:
            - "f_beta" (default): F-beta della sola classe anomalia (positive
              class). ATTENZIONE: con dataset molto sbilanciati (es. CICIoT,
              dove l'anomalia è la stragrande maggioranza dei campioni), questa
              metrica può ignorare quasi del tutto quanto il modello sbaglia
              sulla classe normale, perché il suo peso sulla F-beta della
              classe di maggioranza è trascurabile.
            - "macro_f1": media aritmetica tra F1 della classe anomalia e F1
              della classe normale. Pesa le due classi allo stesso modo
              indipendentemente da quante righe ha ciascuna.
            - "balanced_accuracy": media tra recall della classe anomalia e
              recall della classe normale (equivalente alla balanced accuracy
              binaria). Utile quando l'obiettivo primario è non perdere né
              troppi attacchi né troppo traffico legittimo.
        """
        precision, recall, thresholds = precision_recall_curve(y_true, scores)

        # precision_recall_curve restituisce un punto "virtuale" in più
        # (soglia = +inf, recall = 0) rispetto a thresholds: lo scartiamo
        # per allineare gli array
        precision_t = precision[:-1]
        recall_t = recall[:-1]

        if min_precision is not None:
            mask = precision_t >= min_precision
            if not mask.any():
                raise ValueError(
                    f"Nessuna soglia raggiunge precision >= {min_precision}. "
                    f"Precision massima ottenibile su questo set: "
                    f"{precision_t.max():.4f}"
                )
            precision_t = precision_t[mask]
            recall_t = recall_t[mask]
            thresholds = thresholds[mask]

        f_beta = (
            (1 + beta ** 2) * precision_t * recall_t
            / (beta ** 2 * precision_t + recall_t + 1e-12)
        )

        # ---- ricostruiamo le statistiche della classe NORMALE (negativa) ----
        # precision_recall_curve non le fornisce direttamente, ma si possono
        # derivare dai conteggi: precision_t/recall_t sono definite rispetto
        # alla classe anomalia (positiva), quindi da TP e FP ricaviamo TN/FN.
        y_true = np.asarray(y_true)
        total_pos = float(np.sum(y_true == 1))   # anomalie totali
        total_neg = float(np.sum(y_true == 0))   # normali totali

        with np.errstate(divide="ignore", invalid="ignore"):
            TP = recall_t * total_pos
            FP = np.where(precision_t > 0, TP * (1.0 / precision_t - 1.0), total_neg)
            FN = total_pos - TP
            TN = total_neg - FP
            TN = np.clip(TN, 0.0, total_neg)

            recall_normal = np.divide(
                TN, total_neg, out=np.zeros_like(TN), where=total_neg > 0
            )
            denom_prec_normal = TN + FN
            precision_normal = np.divide(
                TN, denom_prec_normal,
                out=np.zeros_like(TN), where=denom_prec_normal > 0
            )
            denom_f1_normal = precision_normal + recall_normal
            f1_normal = np.divide(
                2 * precision_normal * recall_normal, denom_f1_normal,
                out=np.zeros_like(TN), where=denom_f1_normal > 0
            )

        f1_anomaly = (
            2 * precision_t * recall_t / (precision_t + recall_t + 1e-12)
        )
        macro_f1 = (f1_normal + f1_anomaly) / 2.0

        balanced_accuracy = (recall_t + recall_normal) / 2.0

        if metric == "f_beta":
            score = f_beta
        elif metric == "macro_f1":
            score = macro_f1
        elif metric == "balanced_accuracy":
            score = balanced_accuracy
        else:
            raise ValueError(
                f"metric sconosciuta: {metric!r}. "
                "Valori validi: 'f_beta', 'macro_f1', 'balanced_accuracy'."
            )

        best_idx = int(np.argmax(score))

        return {
            "threshold": float(thresholds[best_idx]),
            "precision": float(precision_t[best_idx]),
            "recall": float(recall_t[best_idx]),
            "f_beta": float(f_beta[best_idx]),
            "beta": beta,
            "precision_normal": float(precision_normal[best_idx]),
            "recall_normal": float(recall_normal[best_idx]),
            "f1_normal": float(f1_normal[best_idx]),
            "macro_f1": float(macro_f1[best_idx]),
            "balanced_accuracy": float(balanced_accuracy[best_idx]),
            "metric": metric,
            "curve": {
                "precision": precision,
                "recall": recall,
                "thresholds": thresholds,
            },
        }

    #helper condiviso da test(), evaluate() e calibrate_threshold_pr():
    #restituisce (X, y) escludendo i campioni normali già usati in training,
    #così qualunque valutazione successiva è fatta solo su dati mai visti
    #dal modello (niente data leakage)
    def _get_holdout_eval_data(self):
        if self.train_normal_idx is None:
            print(
                "ATTENZIONE: train_normal_idx non impostato (train() non "
                "ancora chiamato?): valutazione su self.X/self.y senza "
                "esclusione degli indici di training."
            )
            return self.X, self.y

        mask = ~self.X.index.isin(self.train_normal_idx)
        return self.X.loc[mask], self.y.loc[mask]

    #orchestrazione completa: separa uno split di calibrazione ETICHETTATO
    #(diverso dal test set finale) e ci calibra la soglia
    def calibrate_threshold_pr(self, model, calibration_fraction=0.15, beta=1.0,
                                min_precision=None, random_state=42, plot_path=None,
                                metric="f_beta", anomaly_ratio=None):
        """
        Calibra la soglia in modo supervisionato usando precision_recall_curve
        su una frazione dei dati etichettati, tenuta separata dal resto per
        evitare data leakage tra la scelta della soglia e la valutazione finale.

        IMPORTANTE: dopo questa chiamata, usa il X_test/y_test restituiti
        (e NON self.X/self.y) in test()/evaluate(), altrimenti staresti
        misurando le performance sugli stessi dati usati per scegliere
        la soglia, ottenendo risultati ottimisticamente distorti.

        metric: vedi find_best_threshold_pr. Con dataset molto sbilanciati
                (es. CICIoT, dove l'anomalia è >95% dei campioni) preferire
                "macro_f1" o "balanced_accuracy" invece del default "f_beta",
                che altrimenti ottimizza quasi solo la classe di maggioranza.

        anomaly_ratio: rapporto anomalie/normali usato nel set di
                calibrazione (sottocampionando le anomalie in eccesso).
                - None (default, CONSIGLIATO): nessun ricampionamento,
                  si usa la distribuzione naturale del dataset (quella
                  vera anche in produzione). precision/recall calcolate
                  su questo set riflettono il prior reale.
                - un numero (es. 1.0): forza un rapporto anomalie:normali
                  fisso nel set di calibrazione. ATTENZIONE: se il rapporto
                  imposto è molto diverso dal prior reale (es. 1:1 quando
                  in produzione le anomalie sono il 97%), precision e
                  recall calcolate durante la calibrazione NON sono più
                  rappresentative del comportamento a soglia fissata nel
                  mondo reale, perché la precision dipende dal prior.
                  La soglia scelta massimizzando macro_f1/balanced_accuracy
                  su un prior artificiale può quindi non essere ottimale
                  quando applicata al prior reale.

        Ritorna: (threshold, X_test, y_test)
        """
        # Partiamo SOLO dai dati mai visti in training (esclude l'80% di
        # X_normal usato dentro train()), altrimenti sia il set di
        # calibrazione sia quello di test potrebbero contenere campioni
        # normali già "memorizzati" dal VAE
        X_available, y_available = self._get_holdout_eval_data()

        X_calib, X_test, y_calib, y_test = train_test_split(
            X_available, y_available,
            test_size=1 - calibration_fraction,
            stratify=y_available,
            random_state=random_state
        )

        # ==========================================================
        # CALIBRAZIONE STRATIFICATA (eventualmente ristretta)
        # ==========================================================
        normal_idx = y_calib[y_calib == 0].index
        anomaly_idx = y_calib[y_calib == 1].index
        n_normal = len(normal_idx)

        if anomaly_ratio is None:
            # Nessun ricampionamento: usiamo X_calib/y_calib così come
            # escono dallo split stratificato, quindi con lo stesso
            # prior (rapporto normali/anomalie) del dataset reale.
            X_calib_restricted = X_calib
            y_calib_restricted = y_calib
            anomaly_idx_sampled = anomaly_idx
        else:
            # Calcoliamo il tetto massimo per la classe anomalia
            n_anomaly_target = int(n_normal * anomaly_ratio)

            if len(anomaly_idx) > n_anomaly_target:
                rng = np.random.default_rng(random_state)
                anomaly_idx_sampled = rng.choice(anomaly_idx, n_anomaly_target, replace=False)
            else:
                anomaly_idx_sampled = anomaly_idx

            # Creiamo il set di calibrazione ristretto
            calib_idx = normal_idx.union(anomaly_idx_sampled)
            X_calib_restricted = X_calib.loc[calib_idx]
            y_calib_restricted = y_calib.loc[calib_idx]

        calib_errors = self.compute_reconstruction_errors(model, X_calib_restricted)

        result = self.find_best_threshold_pr(
            y_calib_restricted.values, calib_errors, beta=beta, min_precision=min_precision,
            metric=metric
        )

        print("\n==========================================")
        print("CALIBRAZIONE SOGLIA (precision_recall_curve)")
        print(f"Metrica ottimizzata: {metric}")
        print(
            "Distribuzione: NATURALE (nessun ricampionamento)"
            if anomaly_ratio is None
            else f"Distribuzione: ristretta con anomaly_ratio={anomaly_ratio}"
        )
        print("==========================================")
        print(
            f"Campioni di calibrazione usati: {len(X_calib_restricted)} "
            f"(normali: {n_normal}, "
            f"anomalie: {len(anomaly_idx_sampled)})"
        )
        print(f"Soglia scelta: {result['threshold']:.8f}")
        print("--- Classe Anomalia (positive) ---")
        print(f"Precision: {result['precision']:.4f}  Recall: {result['recall']:.4f}")
        print("--- Classe Normale (negative) ---")
        print(f"Precision: {result['precision_normal']:.4f}  Recall: {result['recall_normal']:.4f}")
        print("--- Metriche bilanciate ---")
        print(f"Macro F1: {result['macro_f1']:.4f}  Balanced Accuracy: {result['balanced_accuracy']:.4f}")

        self.threshold = result["threshold"]

        # Restituiamo i dati di test ORIGINALI (non ristretti) per la valutazione
        return result["threshold"],X_test,y_test

    #definiamo il metodo per il calcolo della loss del modello
    #(VERSIONE PURAMENTE UNSUPERVISED: il modello vede solo traffico normale,
    #quindi non c'è più bisogno di label, margin loss o componente contrastiva)
    @staticmethod
    def vae_loss(reconstructed, x, mu, logvar, beta=1.0):
        per_sample_recon = torch.sum(
            nn.functional.mse_loss(reconstructed, x, reduction="none"), dim=1
        )
        per_sample_kl = -0.5 * torch.sum(
            1 + logvar - mu.pow(2) - logvar.exp(), dim=1
        )

        recon_loss = torch.mean(per_sample_recon)
        kl_loss = torch.mean(per_sample_kl)
        loss = recon_loss + beta * kl_loss

        return loss, recon_loss, kl_loss

    #definiamo lo schedule di annealing per beta (evita il posterior collapse)
    @staticmethod
    def kl_anneal_beta(epoch, epochs, max_beta=1.0, warmup_frac=0.4):
        warmup_epochs = max(1, int(epochs * warmup_frac))
        if epoch < warmup_epochs:
            return max_beta * (epoch / warmup_epochs)
        return max_beta

    #definiamo il metodo per allenare il modello
    #(il modello vede SOLO traffico normale: il suo compito è imparare a
    #ricostruire bene "la normalità", nient'altro. Le anomalie non entrano
    #mai nel training, così che in fase di test un errore di ricostruzione
    #alto sia un segnale genuino di comportamento mai visto)
    def train(self, epochs=150, patience=20, warmup_frac=0.4, max_beta=1.0,
              max_train_samples=None):
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)

        # Suddivisione del solo traffico normale in train/val
        X_train_normal, X_normal_val = train_test_split(
            self.X_normal,
            test_size=0.20,
            random_state=42,
            shuffle=True,
            stratify=self.type.loc[self.X_normal.index] if self.type is not None else None
        )
        if max_train_samples is not None:
            if max_train_samples < 1:
                raise ValueError("max_train_samples deve essere positivo.")
            if len(X_train_normal) > max_train_samples:
                selected = np.random.default_rng(42).choice(
                    len(X_train_normal), size=max_train_samples, replace=False
                )
                X_train_normal = X_train_normal.iloc[selected]

        print("Campioni totali normali:", len(self.X_normal))
        print(f"Campioni training normale: {len(X_train_normal)}")
        print("Campioni validation normali:", len(X_normal_val))

        # Registriamo gli indici usati in training: serviranno a test() e
        # calibrate_threshold_pr() per escludere questi campioni dalla
        # valutazione ed evitare data leakage
        self.train_normal_idx = X_train_normal.index

        # Conversione in tensori (solo dati normali, nessuna label)
        X_train_tensor = torch.tensor(X_train_normal.values, dtype=torch.float32)
        X_normal_val_tensor = torch.tensor(X_normal_val.values, dtype=torch.float32)

        train_dataset = TensorDataset(X_train_tensor)
        train_loader = DataLoader(
            train_dataset,
            batch_size=64,
            shuffle=True
        )

        model = VAE(
            input_dim=self.input_dim,
            latent_dim=self.latent_dim
        ).to(self.device)

        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

        warmup_epochs = max(1, int(epochs * warmup_frac))
        print(
            f"KL warmup: {warmup_epochs} epoche (beta 0 -> {max_beta}). "
            f"Scheduler ed early stopping restano SOSPESI durante il warmup: "
            f"in questa fase il val_recon_loss sale fisiologicamente perché "
            f"beta cresce, non perché il modello stia peggiorando davvero."
        )

        best_val_recon_loss = float("inf")
        epochs_no_improve = 0
        best_state_dict = None
        X_normal_val_device = X_normal_val_tensor.to(self.device)

        for epoch in range(epochs):
            beta = self.kl_anneal_beta(epoch, epochs, max_beta=max_beta, warmup_frac=warmup_frac)
            model.train()
            total_train_loss = 0

            for batch in train_loader:
                x = batch[0].to(self.device)

                optimizer.zero_grad()
                reconstructed, mu, logvar = model(x)

                loss, reconstruction_loss, kl_loss = self.vae_loss(
                    reconstructed,
                    x,
                    mu,
                    logvar,
                    beta=beta
                )

                loss.backward()
                optimizer.step()
                total_train_loss += loss.item()

            average_train_loss = total_train_loss / len(train_loader)

            model.eval()
            with torch.no_grad():
                recon_val, _, _ = model(X_normal_val_device)
                val_recon_loss = nn.functional.mse_loss(
                    recon_val, X_normal_val_device, reduction="mean"
                ).item()

            if (epoch + 1) % 10 == 0:
                current_lr = optimizer.param_groups[0]["lr"]
                print(
                    f"Epoch [{epoch + 1}/{epochs}] "
                    f"Train Loss: {average_train_loss:.6f} | "
                    f"Val Recon Loss: {val_recon_loss:.6f} | "
                    f"Beta: {beta:.3f} | LR: {current_lr:.2e}"
                )

            if epoch < warmup_epochs:
                # Ancora in warmup: il val_recon_loss non è confrontabile
                # tra un'epoca e l'altra (beta sta ancora cambiando), quindi
                # NON applichiamo qui né lo scheduler né l'early stopping.
                # Salviamo comunque lo stato corrente come fallback, per
                # avere sempre un modello valido da ricaricare in caso
                # l'intero training finisse (per qualche motivo) dentro
                # il warmup.
                best_state_dict = {k: v.clone() for k, v in model.state_dict().items()}
                continue

            # Da qui in poi beta = max_beta, stabile: il val_recon_loss è
            # finalmente confrontabile epoca su epoca, quindi scheduler ed
            # early stopping possono ragionare "sul serio".
            scheduler.step(average_train_loss)

            if val_recon_loss < best_val_recon_loss - 1e-6:
                best_val_recon_loss = val_recon_loss
                epochs_no_improve = 0
                best_state_dict = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    print(f"\nEarly stopping all'epoca {epoch + 1}")
                    break

        if best_state_dict is not None:
            model.load_state_dict(best_state_dict)

        print("\nTraining completato.")

        # Fit delle statistiche dell'anomaly score arricchito, SOLO sul
        # traffico normale di validazione (mai visto in training, mai
        # etichette coinvolte: resta un fit interamente unsupervised)
        model.eval()

        with torch.no_grad():
            X_normal_val_tensor = X_normal_val_tensor.to(self.device)
            normal_val_features = self._compute_score_features(model, X_normal_val_tensor)

        self._score_mean_ = normal_val_features.mean(axis=0)
        cov = np.cov(normal_val_features, rowvar=False)
        # Regolarizzazione per stabilità numerica (evita covarianze singolari
        # o mal condizionate quando due componenti sono quasi collineari)
        cov = cov + np.eye(cov.shape[0]) * 1e-6
        self._score_cov_inv_ = np.linalg.inv(cov)

        normal_val_errors = self._mahalanobis(normal_val_features)

        print("\n==========================================")
        print("VALUTAZIONE ANOMALY SCORE (solo normali held-out)")
        print("Score = distanza di Mahalanobis su [mse, max_error, kl]")
        print("==========================================")
        print("Mean anomaly score:", normal_val_errors.mean())
        print("Max anomaly score:", normal_val_errors.max())
        print("Min anomaly score:", normal_val_errors.min())



        self.model = model


        return model

    #applicato su TUTTO il dataset (normale + anomalo): il modello deve
    #distinguere da solo cosa è normale e cosa non lo è, in base a quanto
    #bene riesce a ricostruire ogni campione rispetto alla soglia
    def test(self, model, threshold, X_eval=None, y_eval=None):
        """
        X_eval / y_eval: opzionali. Se non forniti, il test viene fatto su
        self.X / self.y ESCLUDENDO i campioni normali già usati in
        training (vedi _get_holdout_eval_data), per non valutare il
        modello su dati che ha già visto. Se la soglia è stata calibrata
        con calibrate_threshold_pr(), passare qui il test set restituito
        da quel metodo per evitare data leakage tra calibrazione e test.
        """

        print("\n==========================================")
        print("TEST ANOMALY DETECTION")
        print("==========================================")

        if X_eval is None:
            X_eval, y_eval = self._get_holdout_eval_data()
        elif y_eval is None:
            raise ValueError(
                "Se passi X_eval devi passare anche il corrispondente y_eval."
            )

        reconstruction_errors = self.compute_reconstruction_errors(model, X_eval)

        #classifichiamo i risultati
        predictions = (
                reconstruction_errors > threshold
        ).astype(int)

        y_true = y_eval.values

        #stampiamo i risultati
        print("Campioni totali:", len(y_true))

        print(
            "Campioni classificati come normali:",
            np.sum(predictions == 0)
        )

        print(
            "Campioni classificati come anomalie:",
            np.sum(predictions == 1)
        )

        return predictions, reconstruction_errors

    def evaluate(self, predictions, y_eval=None):
        """
        y_eval: opzionale, le label vere corrispondenti a `predictions`.
        Se non fornito, usa lo stesso default holdout di test() (self.y
        escludendo gli indici usati in training), quindi combacia con le
        predictions ottenute da test() chiamato senza X_eval/y_eval. Se
        invece hai valutato su un test set esplicito (es. quello di
        calibrate_threshold_pr()), passa qui il relativo y_test.
        """

        if y_eval is None:
            _, y_eval = self._get_holdout_eval_data()

        y_true = y_eval.values

        accuracy = accuracy_score(
            y_true,
            predictions
        )

        precision = precision_score(
            y_true,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_true,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_true,
            predictions,
            zero_division=0
        )

        cm = confusion_matrix(
            y_true,
            predictions
        )

        print("\n==========================================")
        print("RISULTATI ANOMALY DETECTION")
        print("==========================================")

        print(f"Accuracy : {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall   : {recall:.4f}")
        print(f"F1-Score : {f1:.4f}")

        print("\nConfusion Matrix:")
        print(cm)

        print("\nClassification Report:")
        print(
            classification_report(
                y_true,
                predictions,
                target_names=["Normal", "Anomaly"],
                zero_division=0
            )
        )

        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "confusion_matrix": cm
        }

    # =====================================================================
    # EXPLAINABILITY
    # =====================================================================
    # L'idea: per ogni campione "interessante" (anomalia rilevata
    # correttamente, falso positivo, falso negativo) ricostruiamo i segnali
    # numerici che hanno determinato il verdetto del VAE - errore di
    # ricostruzione medio/massimo, divergenza KL, e le singole feature che
    # contribuiscono di più all'errore - e li passiamo a un LLM che genera
    # una spiegazione leggibile in italiano. Il testo generato NON è mai la
    # fonte di verità: è sempre accompagnato dai numeri grezzi in
    # appendice, così chi legge può verificare quanto scritto dall'LLM.

    #forward pass completo sul modello, con TUTTE le informazioni
    #per-feature necessarie per l'explainability (a differenza di
    #_compute_score_features, che tiene solo gli aggregati mse/max/kl)
    def _compute_full_diagnostics(self, model, X_df):
        model.eval()
        X_tensor = torch.tensor(X_df.values, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            reconstructed, mu, logvar = model(X_tensor)
            squared_errors = (X_tensor - reconstructed) ** 2
            mse = torch.mean(squared_errors, dim=1)
            max_error = torch.max(squared_errors, dim=1).values
            kl = -0.5 * torch.sum(
                1 + logvar - mu.pow(2) - logvar.exp(), dim=1
            )
        return {
            "original": X_tensor.cpu().numpy(),
            "reconstructed": reconstructed.cpu().numpy(),
            "squared_errors": squared_errors.cpu().numpy(),
            "mse": mse.cpu().numpy(),
            "max_error": max_error.cpu().numpy(),
            "kl": kl.cpu().numpy(),
        }

    #wrapper unico per chiamare provider LLM diversi (Anthropic, OpenAI,
    #Ollama locale) con la stessa interfaccia: explain_anomalies non deve
    #sapere quale provider è dietro la chiamata
    def _call_llm(self, prompt, system=None, provider="anthropic",
                   api_key=None, model_name=None, max_tokens=600):
        provider = provider.lower()

        if provider == "anthropic":
            import anthropic
            key = api_key or os.environ.get("ANTHROPIC_API_KEY")
            if not key:
                raise RuntimeError(
                    "Imposta la variabile d'ambiente ANTHROPIC_API_KEY "
                    "oppure passa api_key esplicitamente."
                )
            client = anthropic.Anthropic(api_key=key)
            response = client.messages.create(
                model=model_name or "claude-sonnet-5",
                max_tokens=max_tokens,
                system=system or "",
                messages=[{"role": "user", "content": prompt}],
            )
            return "".join(
                block.text for block in response.content if block.type == "text"
            )

        elif provider == "openai":
            import openai
            key = api_key or os.environ.get("OPENAI_API_KEY")
            if not key:
                raise RuntimeError(
                    "Imposta la variabile d'ambiente OPENAI_API_KEY "
                    "oppure passa api_key esplicitamente."
                )
            client = openai.OpenAI(api_key=key)
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})
            response = client.chat.completions.create(
                model=model_name or "gpt-4o-mini",
                max_tokens=max_tokens,
                messages=messages,
            )
            return response.choices[0].message.content

        elif provider == "ollama":
            import requests
            full_prompt = (f"{system}\n\n{prompt}" if system else prompt)
            response = requests.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": model_name or "llama3",
                    "prompt": full_prompt,
                    "stream": False,
                },
                timeout=120,
            )
            response.raise_for_status()
            return response.json().get("response", "")

        elif provider == "groq":
            # GroqCloud: livello gratuito senza carta di credito e senza
            # la restrizione EEA/UK/Svizzera che invece si applica a
            # Gemini (in EEA, Google richiede un account di fatturazione
            # anche per i modelli "gratuiti" - vedi
            # https://ai.google.dev/gemini-api/docs/billing). Chiave su
            # https://console.groq.com/keys. API compatibile OpenAI.
            import requests
            key = api_key or os.environ.get("GROQ_API_KEY")
            if not key:
                raise RuntimeError(
                    "Imposta la variabile d'ambiente GROQ_API_KEY "
                    "(chiave gratuita su https://console.groq.com/keys) "
                    "oppure passa api_key esplicitamente."
                )
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})
            response = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {key}",
                    "Content-Type": "application/json",
                },
                json={
                    # llama-3.3-70b-versatile è stato decommissionato da
                    # Groq il 16 agosto 2026 (causa del 404): usiamo il
                    # modello di produzione attualmente raccomandato al
                    # suo posto. Elenco modelli aggiornato:
                    # https://console.groq.com/docs/models
                    "model": model_name or "openai/gpt-oss-120b",
                    "messages": messages,
                    "max_tokens": max_tokens,
                },
                timeout=120,
            )
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"]

        elif provider == "gemini":
            # Google AI Studio: livello gratuito senza carta di credito
            # (chiave su https://aistudio.google.com/apikey). I limiti
            # esatti (richieste/giorno, richieste/minuto) dipendono dal
            # modello scelto e possono cambiare: controllare la pagina
            # "Rate limits" della documentazione Gemini se si ottengono
            # errori 429 (rate limit superato).
            import requests
            key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            if not key:
                raise RuntimeError(
                    "Imposta la variabile d'ambiente GEMINI_API_KEY "
                    "(chiave gratuita su https://aistudio.google.com/apikey) "
                    "oppure passa api_key esplicitamente."
                )
            # "gemini-flash-latest" è un alias auto-aggiornante: punta
            # sempre al modello Flash stabile più recente, quindi non si
            # rompe quando Google ritira una versione specifica (successo
            # già a gemini-2.0-flash, ritirato il 1 giugno 2026). Se serve
            # riproducibilità stretta per la tesi, puoi comunque fissare
            # una versione precisa passando model_name esplicitamente.
            gemini_model = model_name or "gemini-flash-latest"
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{gemini_model}:generateContent?key={key}"
            )
            payload = {"contents": [{"parts": [{"text": prompt}]}]}
            if system:
                payload["systemInstruction"] = {"parts": [{"text": system}]}
            response = requests.post(url, json=payload, timeout=120)
            response.raise_for_status()
            data = response.json()
            return data["candidates"][0]["content"]["parts"][0]["text"]

        else:
            raise ValueError(
                f"Provider LLM non supportato: {provider!r}. "
                "Valori validi: 'anthropic', 'openai', 'ollama', 'groq', 'gemini'."
            )

    #costruisce il prompt per un singolo campione, con TUTTI i segnali
    #numerici necessari perché l'LLM possa spiegare il verdetto senza
    #dover inventare nulla
    @staticmethod
    def _build_sample_prompt(sample_id, outcome_label, type_attack,
                              y_true_label, y_pred_label, score, threshold,
                              mse, max_error, kl, top_features, top_k):
        feature_lines = "\n".join(
            f"  - {name}: valore reale={real:.4f}, valore ricostruito={rec:.4f}, "
            f"errore quadratico={err:.6f}"
            for name, real, rec, err in top_features
        )

        prompt = f"""Campione #{sample_id}
Esito del modello: {outcome_label}
Tipologia di traffico reale: {type_attack}
Etichetta reale: {y_true_label}
Etichetta predetta dal modello: {y_pred_label}

--- Segnali numerici ---
Anomaly score (distanza di Mahalanobis su [mse, max_error, kl]): {score:.6f}
Soglia di decisione: {threshold:.6f}
Errore di ricostruzione medio (MSE su tutte le feature): {mse:.6f}
Errore di ricostruzione massimo (feature peggio ricostruita): {max_error:.6f}
Divergenza KL (quanto la codifica latente è atipica rispetto al prior N(0,1)): {kl:.6f}

--- Le {top_k} feature con errore di ricostruzione più alto (valori scalati 0-1) ---
{feature_lines}

Scrivi una spiegazione di 4-8 frasi, rivolta a un analista di sicurezza, che
colleghi questi numeri al verdetto del modello. Se l'esito è un errore del
modello (falso positivo o falso negativo), ipotizza la causa più plausibile
guardando quali feature sono più vicine o più distanti dal comportamento
normale atteso."""
        return prompt

    #metodo principale: genera un report di explainability testuale (.txt)
    #con una spiegazione dettagliata per ogni campione selezionato
    def explain_anomalies(self, model, X_eval, y_eval, predictions,
                           reconstruction_errors, threshold, type_eval=None,
                           output_path="explainability_report.txt",
                           llm_provider="groq", api_key=None,
                           model_name=None, top_k_features=5,
                           max_samples=None, include_cases=("TP", "FP", "FN"),
                           sleep_between_calls=0.0):
        """
        Genera un report .txt con una spiegazione in linguaggio naturale
        per ogni campione selezionato, basata SOLO sui segnali numerici
        prodotti dal VAE (nessuna informazione inventata dall'LLM: ogni
        spiegazione è accompagnata dai dati grezzi in appendice).

        Parametri
        ---------
        model, X_eval, y_eval, predictions, reconstruction_errors, threshold:
            stessi oggetti usati/restituiti da test() sullo stesso split
            (es. quello restituito da calibrate_threshold_pr).
        type_eval: Series opzionale, allineata per indice a X_eval/y_eval,
            con la tipologia di traffico/attacco (es. type_test.loc[y_test.index]
            in main.py). Se None, la tipologia non compare nel report.
        output_path: percorso del file .txt di output.
        llm_provider: "groq" (default, gratuito: chiave su
            https://console.groq.com/keys, nessuna restrizione geografica),
            "gemini" (gratuito solo FUORI da UE/EEA/UK/Svizzera: in
            quelle aree Google richiede un account di fatturazione anche
            per i modelli "gratuiti", vedi
            https://ai.google.dev/gemini-api/docs/billing), "ollama"
            (gratuito, locale, nessun limite ma richiede un server Ollama
            attivo), "anthropic" o "openai" (entrambi a pagamento).
        api_key: se None, viene letta la variabile d'ambiente corrispondente
            al provider (GEMINI_API_KEY / ANTHROPIC_API_KEY / OPENAI_API_KEY).
            Non serve per "ollama".
        model_name: modello specifico da usare presso il provider scelto.
            Se None, viene usato un default ragionevole per provider.
        top_k_features: quante feature (per errore di ricostruzione) mostrare
            nella spiegazione e nell'appendice di ciascun campione.
        max_samples: limite massimo di campioni da spiegare (le chiamate
            LLM hanno un costo). Il budget viene ripartito in modo
            STRATIFICATO tra le categorie di include_cases presenti nello
            split, così il report contiene sempre sia falsi positivi che
            falsi negativi e non solo i campioni con score più alto (che
            sarebbero quasi tutti TP, dato che i FN stanno per definizione
            sotto soglia). Dentro ogni categoria vengono tenuti i casi più
            lontani dalla soglia, cioè quelli su cui il modello è più
            "convinto" e che sono quindi diagnosticamente più interessanti.
            Può essere:
            - un int (es. 30): quota equa tra le categorie presenti, con
              redistribuzione automatica degli slot non usati (se una
              categoria ha meno campioni della sua quota, gli slot liberi
              vanno alle altre);
            - un dict (es. {"TP": 10, "FP": 10, "FN": 10}): budget esplicito
              per categoria, se vuoi controllare tu il mix.
        include_cases: quali categorie di esito includere nel report:
            "TP" = anomalia rilevata correttamente
            "FP" = falso positivo (normale segnalato come anomalia)
            "FN" = falso negativo (attacco reale non rilevato)
            "TN" (campioni normali classificati correttamente) è escluso
            di default perché non interessante ai fini diagnostici.
        sleep_between_calls: secondi di pausa tra una chiamata LLM e la
            successiva, utile per non superare i rate limit dell'API.
        """
        cases_validi = {"TP", "FP", "FN", "TN"}
        include_cases = set(include_cases)
        if not include_cases.issubset(cases_validi):
            raise ValueError(
                f"include_cases contiene valori non validi: "
                f"{include_cases - cases_validi}. Valori ammessi: {cases_validi}"
            )

        y_true_arr = y_eval.values
        n = len(y_true_arr)

        if len(predictions) != n or len(reconstruction_errors) != n:
            raise ValueError(
                "X_eval/y_eval/predictions/reconstruction_errors devono "
                "avere tutti la stessa lunghezza e lo stesso ordine "
                "(devono provenire dalla stessa chiamata a test())."
            )

        # classifichiamo ogni campione in TP/FP/FN/TN
        outcomes = []
        for pred, true in zip(predictions, y_true_arr):
            if pred == 1 and true == 1:
                outcomes.append("TP")
            elif pred == 1 and true == 0:
                outcomes.append("FP")
            elif pred == 0 and true == 1:
                outcomes.append("FN")
            else:
                outcomes.append("TN")

        selected_positions = [
            i for i in range(n) if outcomes[i] in include_cases
        ]

        if not selected_positions:
            print(
                "Nessun campione corrisponde a include_cases "
                f"{include_cases}: nessun report generato."
            )
            return

        # avvisiamo subito se una categoria richiesta non esiste proprio in
        # questo split: nessuna selezione potrà farla comparire nel report
        outcome_counts = {c: outcomes.count(c) for c in sorted(include_cases)}
        for c, n_c in outcome_counts.items():
            if n_c == 0:
                print(
                    f"NOTA: nessun campione di tipo {c} in questo split "
                    "(il report non potrà contenerne)."
                )

        # Se i campioni selezionati superano il budget, NON teniamo
        # semplicemente quelli con anomaly score più alto: i FN hanno per
        # definizione uno score SOTTO soglia, quindi finirebbero sempre in
        # fondo alla classifica e il report conterrebbe di fatto solo TP
        # (più qualche FP). Distribuiamo invece il budget di chiamate LLM
        # tra le categorie effettivamente presenti, così nel report
        # compaiono sia falsi positivi che falsi negativi.
        if max_samples is not None:
            by_outcome = {}
            for p in selected_positions:
                by_outcome.setdefault(outcomes[p], []).append(p)
            categorie = sorted(by_outcome)

            # dentro ogni categoria ordiniamo per distanza dalla soglia: i
            # casi più lontani sono i più informativi, in entrambe le
            # direzioni (un FP con score altissimo o un FN con score
            # bassissimo raccontano molto più di un caso borderline)
            for posizioni in by_outcome.values():
                posizioni.sort(
                    key=lambda p: abs(reconstruction_errors[p] - threshold),
                    reverse=True
                )

            if isinstance(max_samples, dict):
                # budget esplicito per categoria, es. {"TP": 10, "FP": 10, "FN": 10}
                quota = {c: int(max_samples.get(c, 0)) for c in categorie}
            else:
                # quota equa tra le categorie presenti; gli slot del resto
                # della divisione vanno alle categorie più rare, che
                # altrimenti rischiano di sparire dal report
                quota = {c: max_samples // len(categorie) for c in categorie}
                resto = max_samples - sum(quota.values())
                for c in sorted(categorie, key=lambda c: len(by_outcome[c])):
                    if resto <= 0:
                        break
                    quota[c] += 1
                    resto -= 1

            # se una categoria ha meno campioni della sua quota, gli slot
            # liberi vengono redistribuiti alle categorie ancora capienti
            # (partiamo dalle più rare, che sono quelle che "avanzano")
            scelte = {}
            avanzo = 0
            for c in sorted(categorie, key=lambda c: len(by_outcome[c])):
                n_c = min(quota[c] + avanzo, len(by_outcome[c]))
                scelte[c] = by_outcome[c][:n_c]
                avanzo = quota[c] + avanzo - n_c

            nuove_posizioni = [p for c in categorie for p in scelte[c]]

            if len(nuove_posizioni) < len(selected_positions):
                print(
                    f"ATTENZIONE: {len(selected_positions)} campioni "
                    f"selezionati superano max_samples={max_samples}. Viene "
                    "tenuto un campione stratificato per esito: "
                    + ", ".join(
                        f"{c}={len(scelte[c])}/{len(by_outcome[c])}"
                        for c in categorie
                    )
                )

            selected_positions = nuove_posizioni
            # ripristiniamo l'ordine originale per un report più leggibile
            selected_positions.sort()

        # un'unica passata forward sul modello per tutto X_eval: molto più
        # efficiente che rifare il forward campione per campione
        diagnostics = self._compute_full_diagnostics(model, X_eval)
        feature_names = X_eval.columns.tolist()

        outcome_labels = {
            "TP": "Anomalia rilevata correttamente (Vero Positivo)",
            "FP": "Falso Positivo: traffico normale segnalato erroneamente come anomalia",
            "FN": "Falso Negativo: attacco reale NON rilevato dal modello",
            "TN": "Traffico normale classificato correttamente",
        }

        print(
            f"\nGenerazione explainability per {len(selected_positions)} "
            f"campioni su {n} totali (provider={llm_provider})..."
        )

        with open(output_path, "w", encoding="utf-8") as f:
            f.write("REPORT DI EXPLAINABILITY - ANOMALY DETECTION (VAE)\n")
            f.write(f"Generato il: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Provider LLM: {llm_provider} (modello: {model_name or 'default'})\n")
            f.write(f"Soglia di decisione: {threshold:.6f}\n")
            f.write(f"Casi inclusi: {sorted(include_cases)}\n")
            f.write(f"Campioni analizzati: {len(selected_positions)} su {n} totali\n")
            f.write("=" * 70 + "\n")

            for count, pos in enumerate(selected_positions, start=1):
                sample_id = X_eval.index[pos]
                outcome = outcomes[pos]
                type_attack = (
                    type_eval.loc[sample_id] if type_eval is not None else "N/A"
                )
                y_true_label = "Anomalia" if y_true_arr[pos] == 1 else "Normale"
                y_pred_label = "Anomalia" if predictions[pos] == 1 else "Normale"

                score = reconstruction_errors[pos]
                mse = diagnostics["mse"][pos]
                max_error = diagnostics["max_error"][pos]
                kl = diagnostics["kl"][pos]
                sq_err_row = diagnostics["squared_errors"][pos]

                # top-k feature per errore di ricostruzione (quelle che il
                # VAE ha ricostruito peggio, cioè il segnale principale
                # dietro l'anomaly score)
                top_idx = np.argsort(sq_err_row)[::-1][:top_k_features]
                top_features = [
                    (
                        feature_names[j],
                        diagnostics["original"][pos, j],
                        diagnostics["reconstructed"][pos, j],
                        sq_err_row[j],
                    )
                    for j in top_idx
                ]

                prompt = self._build_sample_prompt(
                    sample_id=sample_id,
                    outcome_label=outcome_labels[outcome],
                    type_attack=type_attack,
                    y_true_label=y_true_label,
                    y_pred_label=y_pred_label,
                    score=score,
                    threshold=threshold,
                    mse=mse,
                    max_error=max_error,
                    kl=kl,
                    top_features=top_features,
                    top_k=top_k_features,
                )

                system_prompt = (
                    "Sei un esperto di cybersecurity e anomaly detection. "
                    "Il modello è un Variational Autoencoder (VAE) addestrato "
                    "SOLO su traffico di rete normale: un campione viene "
                    "segnalato come anomalia quando il VAE fatica a "
                    "ricostruirlo bene (errore di ricostruzione alto) o "
                    "quando la sua codifica latente è atipica rispetto alla "
                    "distribuzione del normale (divergenza KL alta). Le "
                    "feature numeriche sono scalate in [0,1] tramite "
                    "MinMaxScaler (fit solo sul traffico normale): vanno "
                    "interpretate in termini relativi, non come unità di "
                    "misura originali. Spiega in italiano, in modo chiaro ma "
                    "tecnicamente preciso, basandoti ESCLUSIVAMENTE sui "
                    "numeri forniti, senza inventare informazioni."
                )

                try:
                    explanation = self._call_llm(
                        prompt,
                        system=system_prompt,
                        provider=llm_provider,
                        api_key=api_key,
                        model_name=model_name,
                    ).strip()
                except Exception as e:
                    explanation = f"[ERRORE nella generazione della spiegazione: {e}]"
                    print(f"  Campione {sample_id}: errore LLM ({e})")

                f.write(f"\n{'=' * 70}\n")
                f.write(f"CAMPIONE #{sample_id} - {outcome_labels[outcome]}\n")
                f.write(f"Tipologia reale: {type_attack}\n")
                f.write(f"{'=' * 70}\n\n")
                f.write("SPIEGAZIONE:\n")
                f.write(explanation + "\n\n")
                f.write("--- Dati numerici (appendice) ---\n")
                f.write(f"Anomaly score: {score:.6f}  |  Soglia: {threshold:.6f}\n")
                f.write(
                    f"MSE: {mse:.6f}  |  Max error: {max_error:.6f}  |  "
                    f"KL: {kl:.6f}\n"
                )
                f.write(f"Top {top_k_features} feature per errore di ricostruzione:\n")
                for name, real, rec, err in top_features:
                    f.write(
                        f"  {name:<30s} reale={real:.4f}  "
                        f"ricostruito={rec:.4f}  err^2={err:.6f}\n"
                    )
                f.write("\n")
                f.flush()

                print(f"  [{count}/{len(selected_positions)}] campione {sample_id} ({outcome}) completato")

                if sleep_between_calls:
                    import time
                    time.sleep(sleep_between_calls)

        print(f"\nReport di explainability salvato in: {output_path}")