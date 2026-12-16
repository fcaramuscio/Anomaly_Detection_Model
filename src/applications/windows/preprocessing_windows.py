import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split


def Preprocessing(path, test_size=0.20, n_features=40, random_state=42):
    #definiamo il dataset
    dataset = pd.read_csv(path)

    #verifichiamo il numero di feature del dataset
    number_feature = dataset.shape[1]
    print(number_feature)

    #da questa verifica sappiamo che abbiamo a disposizione 126 feature
    #quindi dividiamo in X e y
    X_all = dataset.drop(columns=["label", "type"])
    y_all = dataset["label"]
    type_all = dataset["type"]

    # Convertiamo tutte le feature in numeriche
    # Gli ' ' diventano NaN
    X_all = X_all.apply(pd.to_numeric, errors="coerce")

    # =====================================================
    # SPLIT DEV / TEST *PRIMA* DI QUALSIASI STATISTICA
    # (mediana, scaler, ranking SMD): tutto ciò che segue è
    # calcolato SOLO sul dev set, il test set resta vergine.
    # =====================================================
    X_dev, X_test, y_dev, y_test, type_dev, type_test = train_test_split(
        X_all, y_all, type_all,
        test_size=test_size,
        random_state=random_state,
        stratify=y_all
    )

    # Controlliamo i NaN (solo sul dev set)
    print("Numero di NaN per feature (dev set):")
    print(X_dev.isna().sum()[X_dev.isna().sum() > 0])

    # Mediana calcolata SOLO sul dev set, poi applicata a entrambi
    # (mai calcolare statistiche sul test set)
    medians = X_dev.median()
    X_dev = X_dev.fillna(medians)
    X_test = X_test.fillna(medians)

    # Controlliamo che non ci siano più NaN
    print("\nNaN rimasti (dev):", X_dev.isna().sum().sum())
    print("NaN rimasti (test):", X_test.isna().sum().sum())

    # Controlliamo i tipi di dato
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

    #selezioniamo le n_features feature (scelte solo sul dev set)
    selected_features = feature_importance.head(n_features)["Feature"].tolist()

    print(f"\nPrime {n_features} feature:")
    print(selected_features)

    print("\nRanking completo:")
    print(feature_importance)

    #le applichiamo a dev e a test con la stessa identica lista
    X_dev = X_dev[selected_features]
    X_test = X_test[selected_features]
    X_normal_dev = X_normal_dev[selected_features]

    dim = X_dev.shape[1]

    print(f"\nCampioni dev: {len(X_dev)} | Campioni test (mai visti): {len(X_test)}")

    return X_dev, X_normal_dev, y_dev, dim, type_dev, X_test, y_test, type_test