#importiamo i pacchetti che ci servono
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.applications.IoT.preprocessing import Preprocessing
from src.model.anomaly_detection_model import AnomalyDetection

#definiamo il percorso dove è presente il database
path = PROJECT_ROOT / "datasets" / "CICIoT" / "CICIoT.csv"

#effettuiamo il preprocessing
X_dev, X_normal_dev, y_dev, dim, type_dev, X_test, y_test, type_test = Preprocessing(path)

#dimensione latente
latent_dim = 8
ad = AnomalyDetection(
    X_dev, X_normal_dev, y_dev, dim, latent_dim, type=type_dev
)

# FIX: train() restituisce SOLO il modello (non piu' una tupla)
model = ad.train(epochs=150, patience=20, max_train_samples=5000)

threshold, _, _ = ad.calibrate_threshold_pr(
    model,
    calibration_fraction=0.15,
    metric="f_beta",
    beta=2,             # pesa il recall dell'anomalia più della precision
    min_precision=0.999,  # vincolo di sicurezza sulla precision dell'anomalia
    anomaly_ratio=None,   # None = distribuzione naturale (prior reale)
    plot_path=str(Path(__file__).resolve().parent / "pr_curve.png")
)

# Il test esterno non è stato usato per preprocessing o calibrazione.
predictions, errors = ad.test(model, threshold, X_eval=X_test, y_eval=y_test)

print("\n==========================================")
print("RISULTATI COMPLETI (tutte le categorie)")
print("==========================================")
metrics = ad.evaluate(predictions, y_eval=y_test)

# ==========================================
# DIAGNOSI ERRORI PER TIPOLOGIA DI TRAFFICO
# ==========================================
mask_errors = predictions != y_test
errors_by_type = type_test[mask_errors].value_counts()
totals_by_type = type_test.value_counts()
# reindex con fill_value=0: le categorie con ZERO errori non compaiono in
# errors_by_type, senza questo passaggio la divisione darebbe NaN invece di 0
errors_by_type = errors_by_type.reindex(totals_by_type.index, fill_value=0)
miss_rate_by_type = (errors_by_type / totals_by_type).sort_values(ascending=False)

print("\n==========================================")
print("MISS RATE PER TIPOLOGIA DI TRAFFICO")
print("==========================================")
print(miss_rate_by_type)

# ==========================================
# VALUTAZIONE SCOPED (analisi secondaria)
# ==========================================
# NOTA: analisi AGGIUNTIVA, non sostitutiva. Il risultato primario resta
# quello completo stampato sopra.
CATEGORIE_FUORI_SCOPE = [
    "XSS", "SQLINJECTION", "COMMANDINJECTION", "DICTIONARYBRUTEFORCE",
    "BACKDOOR_MALWARE", "BROWSERHIJACKING", "UPLOADING_ATTACK",
    "MITM-ARPSPOOFING", "RECON-PINGSWEEP", "RECON-OSSCAN",
    "RECON-PORTSCAN", "RECON-HOSTDISCOVERY", "VULNERABILITYSCAN",
    "DNS_SPOOFING"
]

mask_in_scope = ~type_test.isin(CATEGORIE_FUORI_SCOPE)

predictions_scoped = predictions[mask_in_scope.values]
y_test_scoped = y_test[mask_in_scope]

n_escluse = (~mask_in_scope).sum()
n_totali = len(mask_in_scope)

print("\n==========================================")
print("RISULTATI SCOPED (analisi secondaria)")
print("==========================================")
print(f"Categorie escluse dallo scope: {CATEGORIE_FUORI_SCOPE}")
print(f"Campioni esclusi: {n_escluse} su {n_totali} "
      f"({n_escluse / n_totali * 100:.2f}% del test set)")

metrics_scoped = ad.evaluate(predictions_scoped, y_eval=y_test_scoped)

# ==========================================
# EXPLAINABILITY (report testuale via LLM)
# ==========================================
# La chiave NON va scritta nel codice: impostala come variabile d'ambiente
#   PowerShell:  $env:GROQ_API_KEY="la_tua_nuova_chiave"
ad.explain_anomalies(
    model,
    X_eval=X_test,
    y_eval=y_test,
    predictions=predictions,
    reconstruction_errors=errors,
    threshold=threshold,
    type_eval=type_test,
    output_path="explainability_report_ciciot.txt",
    llm_provider="groq",
    max_samples=30,
    include_cases=("FP", "FN"),  # solo gli errori del modello
)