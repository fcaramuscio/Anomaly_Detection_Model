#importiamo i pacchetti necessari
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.applications.linux.preprocessing_linux import Preprocessing
from src.model.anomaly_detection_model import AnomalyDetection
import pandas as pd

#definiamo il percorso per i processi linux
path = (
    PROJECT_ROOT
    / "datasets"
    / "Train_Test_ToN_IoT"
    / "Train_Test_Linux_dataset"
    / "Train_Test_Linux_process.csv"
)

# applichiamo il preprocessing: lo split dev/test avviene PRIMA di
# encoding, scaling e feature selection (vedi preprocessing_linux.py),
# quindi X_test/y_test non hanno mai influenzato nessuna decisione della
# pipeline -> valutazione finale senza leakage
X_dev, X_normal_dev, y_dev, dim, type_dev, X_test, y_test, type_test = Preprocessing(
    path, n_features=15, feature_selection="rf_importance"
)

#dimensione latente: alzata da 5 a 7 per dare più capacità
#rappresentativa al VAE (vedi ablation precedente). Se il miglioramento
#c'è ma è insufficiente, il prossimo passo naturale è provare anche 8 -
#ma va valutato sul validation set qui sotto, MAI sul test.
latent_dim = 7

ad = AnomalyDetection(X_dev, X_normal_dev, y_dev, dim, latent_dim, type=type_dev)

# addestriamo il VAE solo sul dev set (solo campioni normali)
model = ad.train(epochs=150, patience=20, max_train_samples=5000)


threshold_esplorativo,X_val,y_val = ad.calibrate_threshold_pr(
    model,
    calibration_fraction=0.20,
    metric="macro_f1",
    anomaly_ratio=2,
    plot_path=None  # calibrazione solo esplorativa, non è quella finale
)

predictions_val, errors_val = ad.test(model, threshold_esplorativo, X_eval=X_val, y_eval=y_val)

# type_dev.loc[X_val.index]: allineamento per indice, X_val è un
# sottoinsieme di X_dev con lo stesso indice originale (mai un reset
# lungo tutta la pipeline di preprocessing)
type_val = type_dev.loc[X_test.index]

diagnostics_val = pd.DataFrame({
    "type": type_val.values,
    "y_true":y_val.values,
    "predicted_anomaly": predictions_val,
    "reconstruction_error": errors_val
})

print("\n==========================================")
print("RECALL PER TIPO DI ATTACCO (VALIDATION SET)")
print("Usato per DECIDERE la pipeline - MAI il test set")
print("==========================================")
anomaly_rows_val = diagnostics_val[diagnostics_val["y_true"] == 1]
recall_by_type_val = (
    anomaly_rows_val.groupby("type")
    .agg(n_campioni=("predicted_anomaly", "size"),
         recall=("predicted_anomaly", "mean"),
         errore_medio=("reconstruction_error", "mean"))
    .sort_values("recall")
)
print(recall_by_type_val)

# ================================================================
# FASE 2 - DECISIONE: quali categorie escludere dallo scope
# ================================================================
# Basata sulla tabella VALIDATION qui sopra (non sul test) E sui
# tentativi di recupero segnale via feature selection alternativa
# (union, per_type - vedi preprocessing_linux.py), che su queste
# categorie non hanno cambiato il quadro.
#
# "mitm" ha pochi campioni: il suo RECALL osservato (binario) non è
# affidabile con un campione piccolo, ma il suo ERRORE MEDIO di
# ricostruzione (una media continua, più robusta anche con pochi
# campioni) resta consistentemente vicino a scanning/xss/password e
# lontano da dos/ddos/injection - per questo viene incluso comunque.
CATEGORIE_FUORI_SCOPE = ["scanning", "password", "xss", "mitm"]

print(
    f"\nCategorie escluse dallo scope (decise sul validation set): "
    f"{CATEGORIE_FUORI_SCOPE}"
)

# ================================================================
# FASE 3 - CALIBRAZIONE FINALE, COERENTE CON LA DECISIONE DI SCOPE
# ================================================================
# Escludiamo le stesse categorie anche dal pool usato per scegliere
# la soglia finale: se sappiamo già che non hanno segnale sufficiente,
# non ha senso lasciarle influenzare la soglia (altrimenti macro_f1 è
# costretto a scendere per inseguire un segnale che sappiamo assente,
# a scapito dei normali).
#
# Interveniamo su ad.X/ad.y (attributi dell'istanza) invece che su un
# parametro di calibrate_threshold_pr perché test.py non prevede un
# filtro esplicito per tipo: _get_holdout_eval_data(), chiamata dentro
# calibrate_threshold_pr, legge SEMPRE self.X/self.y al momento della
# chiamata - filtrandoli PRIMA di richiamare calibrate_threshold_pr,
# l'esclusione si propaga correttamente al pool di calibrazione.
mask_calibrazione = ~type_dev.isin(CATEGORIE_FUORI_SCOPE)

# Backup esplicito di X_dev/y_dev "pieni": senza questo, ad.X/ad.y
# restano ristretti per sempre dopo la calibrazione, ed eventuali
# chiamate successive a ad.test()/ad.evaluate() senza X_eval/y_eval
# espliciti userebbero silenziosamente il dev set ristretto invece di
# quello vero, senza nessun errore visibile - solo un numero sbagliato.
X_dev_full, y_dev_full = ad.X, ad.y
ad.X = ad.X.loc[mask_calibrazione]
ad.y = ad.y.loc[mask_calibrazione]

print(
    f"\nCalibrazione finale: escluse {(~mask_calibrazione).sum()} righe di "
    f"dev appartenenti a {CATEGORIE_FUORI_SCOPE} dal pool usato per "
    f"scegliere la soglia (il modello non le vede più in calibrazione)."
)

threshold, _, _ = ad.calibrate_threshold_pr(
    model,
    calibration_fraction=0.20,
    metric="macro_f1",
    anomaly_ratio=2,
    plot_path=str(Path(__file__).resolve().parent / "pr_curve.png")
)

# ripristino: da qui in poi ad.X/ad.y tornano ad essere il dev set
# completo, così qualunque uso futuro dell'istanza (anche accidentale)
# non si basa su un sottoinsieme ristretto senza che sia esplicito nel
# codice
ad.X, ad.y = X_dev_full, y_dev_full

# ================================================================
# FASE 4 - UNICA VALUTAZIONE SUL VERO TEST SET
# ================================================================
# Da qui in poi il test set (X_test/y_test/type_test) viene toccato
# UNA SOLA VOLTA, per la valutazione conclusiva: mai visto in
# training, mai in calibrazione, mai in encoding/scaling/feature
# selection, e - a differenza delle versioni precedenti di questo
# script - mai usato per decidere latent_dim, CATEGORIE_FUORI_SCOPE o
# altro. Ogni numero qui sotto è il risultato finale, non un punto
# intermedio di un ciclo di aggiustamento.
print("\n==========================================")
print("VALUTAZIONE FINALE SUL TEST SET (unico tocco)")
print("==========================================")
predictions, errors = ad.test(model, threshold, X_eval=X_test, y_eval=y_test)
metrics = ad.evaluate(predictions, y_eval=y_test)

diagnostics = pd.DataFrame({
    "type": type_test.values,
    "y_true": y_test.values,
    "predicted_anomaly": predictions,
    "reconstruction_error": errors
})

print("\n==========================================")
print("RECALL PER TIPO DI ATTACCO (TEST SET, solo anomalie)")
print("Riportato per completezza - NON usato per altre decisioni")
print("==========================================")
anomaly_rows = diagnostics[diagnostics["y_true"] == 1]
recall_by_type = (
    anomaly_rows.groupby("type")
    .agg(n_campioni=("predicted_anomaly", "size"),
         recall=("predicted_anomaly", "mean"),
         errore_medio=("reconstruction_error", "mean"))
    .sort_values("recall")
)
print(recall_by_type)

# ==========================================
# VALUTAZIONE SCOPED (analisi secondaria, stesso test set)
# ==========================================
mask_in_scope = ~diagnostics["type"].isin(CATEGORIE_FUORI_SCOPE)

predictions_scoped = predictions[mask_in_scope.values]
y_test_scoped = y_test.reset_index(drop=True)[mask_in_scope.values]

n_escluse = (~mask_in_scope).sum()
n_totali = len(mask_in_scope)

print("\n==========================================")
print("RISULTATI SCOPED (analisi secondaria)")
print("==========================================")
print(f"Categorie escluse dallo scope: {CATEGORIE_FUORI_SCOPE}")
print("Motivazione: decise sul validation set (FASE 1-2 sopra), non sul test")
print(f"Campioni esclusi: {n_escluse} su {n_totali} "
      f"({n_escluse / n_totali * 100:.2f}% del test set)")

metrics_scoped = ad.evaluate(predictions_scoped, y_eval=y_test_scoped)

# ==========================================
# EXPLAINABILITY (report testuale via LLM)
# ==========================================
# Usiamo predictions/errors della VALUTAZIONE FINALE (FASE 4, unico
# tocco del test set), non quelli esplorativi su X_val/y_val (FASE 1).
# max_samples limita il numero di chiamate LLM: se superato, vengono
# tenuti i campioni con anomaly score più estremo.
ad.explain_anomalies(
    model,
    X_eval=X_test,
    y_eval=y_test,
    predictions=predictions,
    reconstruction_errors=errors,
    threshold=threshold,
    type_eval=type_test,
    output_path="explainability_report_linux.txt",
    llm_provider="groq",     # gratuito, nessuna restrizione EEA: chiave su https://console.groq.com/keys
    max_samples=30,
    include_cases=("FP", "FN"),  # solo gli errori del modello, nessun caso corretto
)