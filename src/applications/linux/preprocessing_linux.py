import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import category_encoders as ce


def Preprocessing(path, test_size=0.20, n_features=8, random_state=42,
                   feature_selection="global", top_k_per_type=3,
                   rf_n_estimators=300):
    """
    Ritorna:
        X_dev, X_normal_dev, y_dev, dim, type_dev  -> tutto quello che
            serve per addestrare il VAE e per la calibrazione della
            soglia (calibrate_threshold_pr), MAI il vero test set.
        X_test, y_test, type_test -> test set finale, "vergine": non
            ha influenzato in alcun modo l'encoding, lo scaler né la
            scelta delle feature. type_test serve solo per analisi
            diagnostiche (es. recall per tipo di attacco), non va MAI
            usato per decisioni della pipeline.

    feature_selection:
        "global" (default, comportamento originale) -> le n_features
            feature con la SMD più alta calcolata su "normale vs
            qualunque anomalia insieme". Rischio: se un tipo di
            attacco ha una SMD molto più alta degli altri (es.
            dos/ddos/injection), il ranking finisce per essere
            dominato da lui e ignora le feature specifiche di
            attacchi più "silenziosi" (es. scanning/password/xss).
        "per_type" -> calcola la SMD separatamente per ciascun tipo
            di attacco vs normale, e seleziona l'unione delle migliori
            `top_k_per_type` feature di ciascun tipo. Il numero finale
            di feature non è fissato da n_features in questo caso
            (dipende da quante si sovrappongono tra i vari tipi).
            ATTENZIONE: sostituisce del tutto il set globale, quindi
            può anche PERDERE feature utili che non erano al top per
            nessun singolo tipo ma contribuivano nel complesso (es. sul
            dataset Linux, "NICE" è 6° per SMD globale ma non entra in
            nessuna top-3 per-tipo con top_k_per_type=3: sparirebbe).
        "union" -> parte dal set globale (le n_features feature che
            già funzionano su dos/ddos/injection) e AGGIUNGE le feature
            per-tipo mancanti, senza mai toglierle. Più prudente di
            "per_type": nel peggiore dei casi le feature aggiunte sono
            ridondanti/poco utili, ma non si perde nulla che già
            funzionava.
        "rf_importance" -> allena un RandomForestClassifier SOLO sul
            dev set (mai sul test) su TUTTE le feature disponibili, e
            seleziona le n_features con importanza maggiore. A
            differenza della SMD (univariata: guarda una feature alla
            volta), la Random Forest cattura anche combinazioni non
            lineari fra feature, quindi tende a recuperare segnale che
            la SMD ignora per gli attacchi con impronta debole su
            singole feature ma riconoscibile in combinazione (es.
            scanning/password/xss). Il Random Forest qui è usato SOLO
            come strumento di selezione feature, non entra nella
            pipeline di anomaly detection finale (che resta il VAE non
            supervisionato).

    Stessa logica di preprocessing_windows.py: lo split dev/test
    avviene SUBITO, prima di qualunque statistica derivata dai dati
    (encoding, scaler, ranking SMD), così tutto ciò che segue è
    deciso solo sul dev set e il test set resta genuinamente mai visto.
    test.py non viene toccato: AnomalyDetection va istanziata con
    X_dev/X_normal_dev/y_dev (esattamente come self.X/self.X_normal/
    self.y nella versione originale), e X_test/y_test vanno passati
    esplicitamente a test()/evaluate() per la valutazione finale.
    """
    # definiamo il dataset
    dataset = pd.read_csv(path)

    number_columns = dataset.shape[1]
    print("numero totale di colonne nel csv: ", number_columns)

    # PID -> identificativo, rischio leakage; RTPR -> costante, zero informazione
    X_all = dataset.drop(columns=["label", "type", "PID", "RTPR"])
    y_all = dataset["label"]
    type_all = dataset["type"]

    print("numero di righe di X: ", len(X_all))
    print("numero di colonne di X: ", X_all.shape[1])
    print(X_all.dtypes)

    # normalizziamo piccole incongruenze di stringa prima del bucketing
    X_all["CMD"] = X_all["CMD"].str.strip().str.replace(" ", "-", regex=False)

    # =====================================================
    # SPLIT DEV / TEST *PRIMA* DI QUALSIASI STATISTICA
    # (encoding, scaler, ranking SMD): tutto ciò che segue è
    # calcolato SOLO sul dev set, il test set resta vergine.
    # =====================================================
    X_dev, X_test, y_dev, y_test, type_dev, type_test = train_test_split(
        X_all, y_all, type_all,
        test_size=test_size,
        random_state=random_state,
        stratify=y_all
    )

    low_card_cols = ["POLI", "Status", "State"]
    high_card_col = "CMD"

    # Encoding: fit SOLO sul dev set, transform sul test
    if high_card_col in X_dev.columns:
        binary_encoder = ce.BinaryEncoder(cols=[high_card_col])
        X_dev = binary_encoder.fit_transform(X_dev)
        X_test = binary_encoder.transform(X_test)

    if low_card_cols:
        X_dev = pd.get_dummies(X_dev, columns=low_card_cols, drop_first=False)
        X_test = pd.get_dummies(X_test, columns=low_card_cols, drop_first=False)

        # get_dummies può generare colonne diverse tra dev e test se una
        # categoria rara compare solo in uno dei due: allineiamo le
        # colonne così da avere sempre lo stesso schema (colonne mancanti
        # riempite con 0)
        X_dev, X_test = X_dev.align(X_test, join="outer", axis=1, fill_value=0)

        for df_ in (X_dev, X_test):
            for col in df_.columns:
                if df_[col].dtype == 'bool':
                    df_[col] = df_[col].astype(int)

    # Convertiamo tutte le feature in numeriche (eventuali residui
    # diventano NaN)
    X_dev = X_dev.apply(pd.to_numeric, errors="coerce")
    X_test = X_test.apply(pd.to_numeric, errors="coerce")

    # Controlliamo i NaN (solo sul dev set)
    print("Numero di NaN per feature (dev set):")
    nan_counts = X_dev.isna().sum()
    print(nan_counts[nan_counts > 0] if nan_counts.sum() > 0 else "nessun NaN")

    # Mediana calcolata SOLO sul dev set, poi applicata a entrambi
    # (mai calcolare statistiche sul test set)
    if X_dev.isna().sum().sum() > 0 or X_test.isna().sum().sum() > 0:
        medians = X_dev.median(numeric_only=True)
        X_dev = X_dev.fillna(medians)
        X_test = X_test.fillna(medians)

    print("\nNaN rimasti (dev):", X_dev.isna().sum().sum())
    print("NaN rimasti (test):", X_test.isna().sum().sum())

    print("\nTipi di dati dopo la conversione:")
    print(X_dev.dtypes.value_counts())

    # Scaler: fit SOLO sul dev set, poi trasformiamo anche il test
    # con lo stesso scaler (mai fit_transform sul test set)
    scaler = MinMaxScaler(feature_range=(0, 1))
    X_dev = pd.DataFrame(
        scaler.fit_transform(X_dev),
        columns=X_dev.columns,
        index=X_dev.index
    )
    X_test = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index
    )
    print(X_dev)

    # Separiamo le due classi (solo sul dev set, per il ranking SMD)
    X_normal_dev = X_dev[y_dev == 0]
    X_anomaly_dev = X_dev[y_dev == 1]

    # Medie
    mean_normal = X_normal_dev.mean()
    mean_anomaly = X_anomaly_dev.mean()

    # Varianze
    var_normal = X_normal_dev.var()
    var_anomaly = X_anomaly_dev.var()

    # Deviazione standard combinata
    pooled_std = np.sqrt(
        (var_normal + var_anomaly) / 2
    )

    # Evitiamo divisioni per zero
    pooled_std = pooled_std.replace(0, np.nan)

    # Standardized Mean Difference (calcolata SOLO sul dev set)
    smd = abs(
        (mean_normal - mean_anomaly) / pooled_std
    )

    # Creiamo DataFrame
    feature_importance = pd.DataFrame({
        "Feature": smd.index,
        "Importance": smd.values
    })

    # Rimuoviamo NaN
    feature_importance = feature_importance.dropna()

    # Ordiniamo
    feature_importance = feature_importance.sort_values(
        by="Importance",
        ascending=False
    ).reset_index(drop=True)

    if feature_selection in ("per_type", "union"):
        # ============================================================
        # SELEZIONE PER-TIPO: la SMD globale confronta "qualunque
        # anomalia" contro i normali. Se alcuni tipi di attacco (es.
        # dos/ddos/injection) hanno una SMD enorme su poche feature e
        # altri (es. scanning/password/xss) hanno un'impronta debole
        # su TUTTE le feature, il ranking globale finisce per essere
        # dominato dai primi e ignora completamente i secondi, anche
        # se in fondo alla classifica ci fossero feature specifiche
        # per loro. Qui calcoliamo la SMD separatamente per ciascun
        # tipo di attacco (vs normale) e prendiamo l'unione delle
        # migliori `top_k_per_type` di ciascuno, cosi' ogni tipo ha
        # almeno una possibilita' di essere rappresentato.
        # ============================================================
        attack_types = [t for t in type_dev[y_dev == 1].unique()]
        per_type_features = []
        print(f"\n[{feature_selection}] Selezione per-tipo, top {top_k_per_type} feature per ciascun tipo:")
        for atype in attack_types:
            mask_type = (y_dev == 1) & (type_dev == atype)
            X_type = X_dev[mask_type]
            if len(X_type) < 2:
                print(f"  '{atype}': troppi pochi campioni ({len(X_type)}), salto")
                continue
            mean_type = X_type.mean()
            var_type = X_type.var()
            pooled_type = np.sqrt((var_normal + var_type) / 2).replace(0, np.nan)
            smd_type = abs((mean_normal - mean_type) / pooled_type).dropna()
            smd_type = smd_type.sort_values(ascending=False)
            top_feats = smd_type.head(top_k_per_type)
            print(f"  '{atype}' (n={mask_type.sum()}):")
            print(top_feats.to_string())
            per_type_features.extend(top_feats.index.tolist())

        # rimuoviamo duplicati mantenendo l'ordine di prima apparizione
        per_type_features = list(dict.fromkeys(per_type_features))

        if feature_selection == "union":
            # partiamo dal set globale (quello che GIA' funzionava bene
            # su dos/ddos/injection) e aggiungiamo solo le feature
            # per-tipo che mancano: non si perde mai nulla di quello
            # che andava gia' bene, si aggiunge solo segnale per i
            # tipi piu' silenziosi
            global_features = feature_importance.head(n_features)["Feature"].tolist()
            selected_features = list(dict.fromkeys(global_features + per_type_features))
            print(f"\nFeature globali di partenza ({len(global_features)}): {global_features}")
            print(f"Feature per-tipo aggiunte in più ({len(set(per_type_features) - set(global_features))}): "
                  f"{[f for f in per_type_features if f not in global_features]}")
        else:
            selected_features = per_type_features

        print(f"\nFeature selezionate ({feature_selection}, {len(selected_features)} totali):")
        print(selected_features)
    elif feature_selection == "rf_importance":
        # ============================================================
        # SELEZIONE VIA RANDOM FOREST: la SMD e' univariata (una
        # feature alla volta) e non vede le combinazioni fra feature.
        # Qui alleniamo un RandomForestClassifier SOLO sul dev set
        # (mai sul test - niente leakage) su tutte le feature
        # disponibili, e prendiamo le n_features con importanza
        # maggiore secondo il modello. Il classificatore e' usato
        # ESCLUSIVAMENTE per scegliere le feature: la pipeline di
        # anomaly detection finale resta il VAE non supervisionato.
        # ============================================================
        rf = RandomForestClassifier(
            n_estimators=rf_n_estimators,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1
        )
        rf.fit(X_dev, y_dev)

        rf_importance = pd.DataFrame({
            "Feature": X_dev.columns,
            "Importance": rf.feature_importances_
        }).sort_values(by="Importance", ascending=False).reset_index(drop=True)

        selected_features = rf_importance.head(n_features)["Feature"].tolist()

        print(f"\n[rf_importance] Prime {n_features} feature per importanza (Random Forest, solo dev set):")
        print(selected_features)
        print("\nRanking completo (Random Forest importance):")
        print(rf_importance)
    else:
        # comportamento originale: un unico ranking SMD globale
        selected_features = feature_importance.head(n_features)["Feature"].tolist()

        print(f"\nPrime {n_features} feature:")
        print(selected_features)

    print("\nRanking completo (SMD globale, per riferimento):")
    print(feature_importance)

    # le applichiamo a dev e a test con la stessa identica lista
    X_dev = X_dev[selected_features]
    X_test = X_test[selected_features]
    X_normal_dev = X_normal_dev[selected_features]

    dim = X_dev.shape[1]


    print(f"\nCampioni dev: {len(X_dev)} | Campioni test (mai visti): {len(X_test)}")

    return X_dev, X_normal_dev, y_dev, dim, type_dev, X_test, y_test, type_test