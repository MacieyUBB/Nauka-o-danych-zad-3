# Autor: Maciej Grochowski, nr albumu 66190

"""Porównanie modeli regresyjnych i diagnostyka na zbiorze diabetes.

Uruchomienie z samym plikiem (Python 3.11+):
    python -m pip install numpy scipy scikit-learn matplotlib statsmodels torch
    python .\\regresja.py

Pełny projekt (README.md, README.txt, requirements.txt, wykresy i wyniki CSV):
https://github.com/MacieyUBB/Nauka-o-danych-zad-3

Nie jest wymagany plik requirements.txt ani osobne pobieranie zbioru danych.
Wykresy i pliki CSV są zapisywane obok skryptu.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import shapiro
from sklearn.datasets import load_diabetes
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.stattools import durbin_watson
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


SEED = 42
TEST_SIZE = 0.2
KATALOG_PROJEKTU = Path(__file__).resolve().parent
KATALOG_WYKRESOW = KATALOG_PROJEKTU / "wykresy"


class SiecRegresyjna(nn.Module):
    """Prosta sieć MLP z liniową, jednowymiarową warstwą wyjściową."""

    def __init__(self, liczba_cech: int) -> None:
        super().__init__()
        self.warstwy = nn.Sequential(
            nn.Linear(liczba_cech, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, dane: torch.Tensor) -> torch.Tensor:
        return self.warstwy(dane)


def metryki(y_rzeczywiste: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Oblicza metryki w oryginalnej skali zmiennej celu."""
    return {
        "R2": float(r2_score(y_rzeczywiste, y_pred)),
        "MSE": float(mean_squared_error(y_rzeczywiste, y_pred)),
        "MAE": float(mean_absolute_error(y_rzeczywiste, y_pred)),
    }


def zapisz_csv(sciezka: Path, naglowki: list[str], wiersze: list[list[object]]) -> None:
    with sciezka.open("w", newline="", encoding="utf-8-sig") as plik:
        zapis = csv.writer(plik)
        zapis.writerow(naglowki)
        zapis.writerows(wiersze)


def zapisz_wyniki_modeli(
    wyniki: dict[str, dict[str, float]], nazwa_pliku: str
) -> None:
    wiersze = [
        [nazwa, wynik["R2"], wynik["MSE"], wynik["MAE"]]
        for nazwa, wynik in wyniki.items()
    ]
    zapisz_csv(
        KATALOG_PROJEKTU / nazwa_pliku,
        ["model", "R2", "MSE", "MAE"],
        wiersze,
    )


def dopasuj_siec(
    X_trening: np.ndarray,
    y_trening: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> tuple[dict[str, float], list[float], list[float], np.ndarray]:
    """Trenuje sieć ze wczesnym zatrzymaniem, bez użycia testu do strojenia."""
    X_ucz, X_wal, y_ucz, y_wal = train_test_split(
        X_trening,
        y_trening,
        test_size=0.2,
        random_state=SEED,
    )

    skaler_X = StandardScaler().fit(X_ucz)
    skaler_y = StandardScaler().fit(y_ucz.reshape(-1, 1))
    X_ucz_s = skaler_X.transform(X_ucz).astype(np.float32)
    X_wal_s = skaler_X.transform(X_wal).astype(np.float32)
    X_test_s = skaler_X.transform(X_test).astype(np.float32)
    y_ucz_s = skaler_y.transform(y_ucz.reshape(-1, 1)).astype(np.float32)
    y_wal_s = skaler_y.transform(y_wal.reshape(-1, 1)).astype(np.float32)

    dane_uczace = TensorDataset(
        torch.from_numpy(X_ucz_s),
        torch.from_numpy(y_ucz_s),
    )
    generator = torch.Generator().manual_seed(SEED)
    loader = DataLoader(
        dane_uczace,
        batch_size=32,
        shuffle=True,
        generator=generator,
    )

    torch.manual_seed(SEED)
    model = SiecRegresyjna(X_trening.shape[1])
    funkcja_straty = nn.MSELoss()
    optymalizator = torch.optim.Adam(model.parameters(), lr=0.01)
    historia_uczenia: list[float] = []
    historia_walidacji: list[float] = []
    najlepsza_strata = float("inf")
    najlepsze_wagi: dict[str, torch.Tensor] | None = None
    epok_bez_poprawy = 0

    X_wal_t = torch.from_numpy(X_wal_s)
    y_wal_t = torch.from_numpy(y_wal_s)
    for _ in range(300):
        model.train()
        suma_strat = 0.0
        liczba_probek = 0
        for batch_X, batch_y in loader:
            optymalizator.zero_grad()
            strata = funkcja_straty(model(batch_X), batch_y)
            strata.backward()
            optymalizator.step()
            rozmiar_batcha = len(batch_X)
            suma_strat += strata.item() * rozmiar_batcha
            liczba_probek += rozmiar_batcha

        model.eval()
        with torch.no_grad():
            strata_walidacji = funkcja_straty(model(X_wal_t), y_wal_t).item()
        historia_uczenia.append(suma_strat / liczba_probek)
        historia_walidacji.append(strata_walidacji)

        if strata_walidacji < najlepsza_strata - 1e-6:
            najlepsza_strata = strata_walidacji
            najlepsze_wagi = {
                nazwa: parametr.detach().clone()
                for nazwa, parametr in model.state_dict().items()
            }
            epok_bez_poprawy = 0
        else:
            epok_bez_poprawy += 1
            if epok_bez_poprawy >= 30:
                break

    if najlepsze_wagi is None:
        raise RuntimeError("Nie udało się uzyskać wag sieci z walidacji.")

    model.load_state_dict(najlepsze_wagi)
    model.eval()
    with torch.no_grad():
        pred_s = model(torch.from_numpy(X_test_s)).numpy()
    y_pred = skaler_y.inverse_transform(pred_s).ravel()
    return metryki(y_test, y_pred), historia_uczenia, historia_walidacji, y_pred


def interpretuj_shapiro(p_value: float) -> str:
    if p_value > 0.05:
        return (
            "p > 0,05: brak podstaw do odrzucenia hipotezy o normalności; "
            "nie jest to dowód, że rozkład jest normalny."
        )
    return (
        "p <= 0,05: hipoteza o normalności reszt zostaje odrzucona "
        "na poziomie istotności 0,05."
    )


def interpretuj_durbin_watson(wynik: float) -> str:
    if 1.5 <= wynik <= 2.5:
        return "wartość jest względnie bliska 2, co nie wskazuje na silną autokorelację."
    if wynik < 1.5:
        return "wartość poniżej 2 może wskazywać na dodatnią autokorelację."
    return "wartość powyżej 2 może wskazywać na ujemną autokorelację."


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(1)
    KATALOG_WYKRESOW.mkdir(exist_ok=True)

    X, y = load_diabetes(return_X_y=True)
    nazwy_cech = load_diabetes().feature_names
    X_tr, X_te, y_tr, y_te = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=SEED,
    )
    skaler = StandardScaler().fit(X_tr)
    X_tr_s = skaler.transform(X_tr)
    X_te_s = skaler.transform(X_te)

    print("REGRESJA NA ZBIORZE DIABETES")
    print(f"Liczba obserwacji: {len(y)}; cechy: {len(nazwy_cech)}")
    print(
        f"Podział: trening={len(y_tr)}, test={len(y_te)} "
        f"(test_size={TEST_SIZE}, random_state={SEED})"
    )
    print("Skaler cech dopasowano wyłącznie na danych treningowych.")

    modele = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=0.1, max_iter=50000),
    }
    wyniki_standaryzowane: dict[str, dict[str, float]] = {}
    for nazwa, model in modele.items():
        model.fit(X_tr_s, y_tr)
        y_pred = model.predict(X_te_s)
        wyniki_standaryzowane[nazwa] = metryki(y_te, y_pred)
    print("\n--- 1. Modele po standaryzacji ---")
    for nazwa, wynik in wyniki_standaryzowane.items():
        print(
            f"{nazwa:>16}: R2={wynik['R2']:.3f} "
            f"MSE={wynik['MSE']:.1f} MAE={wynik['MAE']:.1f}"
        )
    zapisz_wyniki_modeli(wyniki_standaryzowane, "wyniki_modeli_standaryzowane.csv")

    fig, ax = plt.subplots(figsize=(8, 5))
    nazwy = list(wyniki_standaryzowane)
    ax.bar(nazwy, [wyniki_standaryzowane[n]["R2"] for n in nazwy], color="#4472C4")
    ax.set(title="Porównanie modeli standaryzowanych", ylabel="R²", ylim=(0, 1))
    ax.tick_params(axis="x", rotation=12)
    fig.tight_layout()
    fig.savefig(KATALOG_WYKRESOW / "01_porownanie_modeli.png", dpi=150)
    plt.close(fig)

    print("\n--- 2. Współczynniki Ridge i ważność permutacyjna ---")
    model_ridge = modele["Ridge"]
    wspolczynniki = model_ridge.coef_
    permutacje = permutation_importance(
        model_ridge,
        X_te_s,
        y_te,
        n_repeats=30,
        random_state=SEED,
        scoring="neg_mean_squared_error",
    )
    kolejnosc_coef = np.argsort(np.abs(wspolczynniki))[::-1]
    kolejnosc_perm = np.argsort(permutacje.importances_mean)[::-1]
    print("Współczynniki Ridge (cechy standaryzowane):")
    for indeks in kolejnosc_coef:
        print(f"{nazwy_cech[indeks]:>8}: {wspolczynniki[indeks]: .3f}")
    print("Ważność permutacyjna (średni wzrost MSE po przetasowaniu):")
    for indeks in kolejnosc_perm:
        print(
            f"{nazwy_cech[indeks]:>8}: "
            f"{permutacje.importances_mean[indeks]:.2f}"
        )

    wiersze_cech = [
        [
            nazwa,
            wspolczynniki[i],
            abs(wspolczynniki[i]),
            permutacje.importances_mean[i],
            permutacje.importances_std[i],
        ]
        for i, nazwa in enumerate(nazwy_cech)
    ]
    zapisz_csv(
        KATALOG_PROJEKTU / "waznosc_cech.csv",
        [
            "cecha",
            "wspolczynnik_ridge",
            "modul_wspolczynnika",
            "waznosc_permutacyjna_wzrost_MSE",
            "odchylenie_waznosci_permutacyjnej",
        ],
        wiersze_cech,
    )

    fig, osie = plt.subplots(1, 2, figsize=(13, 6))
    osie[0].barh(nazwy_cech, wspolczynniki, color="#70AD47")
    osie[0].set(title="Współczynniki Ridge", xlabel="Wartość współczynnika")
    osie[0].invert_yaxis()
    osie[1].barh(
        nazwy_cech,
        permutacje.importances_mean,
        xerr=permutacje.importances_std,
        color="#ED7D31",
    )
    osie[1].set(
        title="Ważność permutacyjna Ridge",
        xlabel="Wzrost MSE po przetasowaniu",
    )
    osie[1].invert_yaxis()
    fig.tight_layout()
    fig.savefig(KATALOG_WYKRESOW / "02_waznosc_cech.png", dpi=150)
    plt.close(fig)

    top_coef = [nazwy_cech[i] for i in kolejnosc_coef[:3]]
    top_perm = [nazwy_cech[i] for i in kolejnosc_perm[:3]]
    print(f"Trzy największe |współczynniki|: {', '.join(top_coef)}.")
    print(f"Trzy najwyższe ważności permutacyjne: {', '.join(top_perm)}.")
    print(
        "Współczynnik opisuje kierunek związku przy pozostałych cechach "
        "ustalonych; permutacja mierzy wpływ cechy na jakość predykcji. "
        "Przy współliniowości ich rankingi mogą się różnić."
    )

    print("\n--- 3. Analiza reszt regresji liniowej ---")
    y_pred_linear = modele["LinearRegression"].predict(X_te_s)
    reszty = y_te - y_pred_linear
    statystyka_shapiro, p_shapiro = shapiro(reszty)
    wynik_dw = float(durbin_watson(reszty))
    print(
        f"Shapiro-Wilk: W={statystyka_shapiro:.3f}, p={p_shapiro:.4f}; "
        f"{interpretuj_shapiro(float(p_shapiro))}"
    )
    print(
        f"Durbin-Watson: {wynik_dw:.3f}; "
        f"{interpretuj_durbin_watson(wynik_dw)}"
    )
    print(
        "Uwaga: diabetes nie jest szeregiem czasowym, a kolejność testu "
        "wynika z losowego podziału; test Durbin-Watsona należy więc "
        "interpretować ostrożnie."
    )
    zapisz_csv(
        KATALOG_PROJEKTU / "reszty_regresji_liniowej.csv",
        ["y_rzeczywiste", "y_przewidywane", "reszta"],
        [
            [rzecz, pred, reszta]
            for rzecz, pred, reszta in zip(y_te, y_pred_linear, reszty)
        ],
    )

    fig, osie = plt.subplots(1, 2, figsize=(12, 5))
    osie[0].hist(reszty, bins=20, color="#4472C4", edgecolor="white")
    osie[0].set(
        title="Histogram reszt na zbiorze testowym",
        xlabel="Reszta (wartość rzeczywista - predykcja)",
        ylabel="Liczba obserwacji",
    )
    osie[1].scatter(y_pred_linear, reszty, s=22, alpha=0.75)
    osie[1].axhline(0, color="red", linestyle="--")
    osie[1].set(
        title="Reszty względem predykcji",
        xlabel="Predykcja",
        ylabel="Reszta",
    )
    fig.tight_layout()
    fig.savefig(KATALOG_WYKRESOW / "03_analiza_reszt.png", dpi=150)
    plt.close(fig)

    print("\n--- 4. Wpływ standaryzacji na modele ---")
    wyniki_surowe: dict[str, dict[str, float]] = {}
    for nazwa, klasa_modelu in (
        ("LinearRegression", LinearRegression),
        ("Ridge", Ridge),
        ("Lasso", Lasso),
    ):
        model = (
            klasa_modelu(alpha=1.0)
            if nazwa == "Ridge"
            else klasa_modelu(alpha=0.1, max_iter=50000)
            if nazwa == "Lasso"
            else klasa_modelu()
        )
        model.fit(X_tr, y_tr)
        wyniki_surowe[nazwa] = metryki(y_te, model.predict(X_te))
    print(f"{'Model':>16} {'R2 surowe':>12} {'R2 stand.':>12} {'MSE surowe':>13} {'MSE stand.':>13}")
    for nazwa in modele:
        print(
            f"{nazwa:>16} {wyniki_surowe[nazwa]['R2']:>12.3f} "
            f"{wyniki_standaryzowane[nazwa]['R2']:>12.3f} "
            f"{wyniki_surowe[nazwa]['MSE']:>13.1f} "
            f"{wyniki_standaryzowane[nazwa]['MSE']:>13.1f}"
        )
    print(
        "Regresja liniowa bez kary jest zasadniczo niezmiennicza na zmianę "
        "skali cech. Ridge i Lasso karzą współczynniki, więc skala cech "
        "zmienia efektywną siłę kary; standaryzacja czyni ją porównywalną. "
        "Użyte alpha=1.0 i alpha=0.1 są stałe, nie dobrane w walidacji."
    )
    zapisz_wyniki_modeli(wyniki_surowe, "wyniki_modeli_surowe.csv")
    zapisz_csv(
        KATALOG_PROJEKTU / "porownanie_skal.csv",
        ["model", "R2_surowe", "MSE_surowe", "MAE_surowe",
         "R2_standaryzowane", "MSE_standaryzowane", "MAE_standaryzowane"],
        [
            [
                nazwa,
                wyniki_surowe[nazwa]["R2"],
                wyniki_surowe[nazwa]["MSE"],
                wyniki_surowe[nazwa]["MAE"],
                wyniki_standaryzowane[nazwa]["R2"],
                wyniki_standaryzowane[nazwa]["MSE"],
                wyniki_standaryzowane[nazwa]["MAE"],
            ]
            for nazwa in modele
        ],
    )

    print("\n--- 5. Sieć neuronowa PyTorch ---")
    wynik_sieci, historia_uczenia, historia_walidacji, y_pred_sieci = dopasuj_siec(
        X_tr, y_tr, X_te, y_te
    )
    wyniki_porownawcze = dict(wyniki_standaryzowane)
    wyniki_porownawcze["Siec_PyTorch"] = wynik_sieci
    print(
        f"{'Siec_PyTorch':>16}: R2={wynik_sieci['R2']:.3f} "
        f"MSE={wynik_sieci['MSE']:.1f} MAE={wynik_sieci['MAE']:.1f}"
    )
    print(
        "Sieć uczy się na standaryzowanych cechach i celu. Metryki są "
        "obliczone po przeliczeniu predykcji do oryginalnej skali celu."
    )
    zapisz_wyniki_modeli(wyniki_porownawcze, "wyniki_modeli_z_siecia.csv")

    fig, ax = plt.subplots(figsize=(8, 5))
    epoki = np.arange(1, len(historia_uczenia) + 1)
    ax.plot(epoki, historia_uczenia, label="trening")
    ax.plot(epoki, historia_walidacji, label="walidacja")
    ax.set(
        title="Uczenie sieci PyTorch (MSE w skali standaryzowanej)",
        xlabel="Epoka",
        ylabel="MSE",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(KATALOG_WYKRESOW / "04_uczenie_sieci.png", dpi=150)
    plt.close(fig)

    indeks_bmi = nazwy_cech.index("bmi")
    X_bmi_tr = X_tr[:, [indeks_bmi]]
    X_bmi_te = X_te[:, [indeks_bmi]]
    model_bmi = LinearRegression().fit(X_bmi_tr, y_tr)
    kolejnosc = np.argsort(X_bmi_te[:, 0])
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(X_bmi_te, y_te, s=18, alpha=0.7, label="dane testowe")
    ax.plot(
        X_bmi_te[kolejnosc],
        model_bmi.predict(X_bmi_te[kolejnosc]),
        color="red",
        label="regresja dla BMI",
    )
    ax.set(title="Regresja liniowa dla jednej cechy", xlabel="BMI", ylabel="Postęp choroby")
    ax.legend()
    fig.tight_layout()
    fig.savefig(KATALOG_WYKRESOW / "05_regresja_bmi.png", dpi=150)
    plt.close(fig)

    najlepszy_model = max(
        wyniki_porownawcze,
        key=lambda nazwa: wyniki_porownawcze[nazwa]["R2"],
    )
    print(f"\nNajwyzsze R2 w tym podziale: {najlepszy_model}.")
    print(
        "R2 i błędy testowe opisują tylko ten podział; wynik sieci zależy "
        "również od inicjalizacji i procesu uczenia. Nie stanowią gwarancji "
        "jakości na nowych próbkach."
    )
    print(f"\nWykresy zapisano w: {KATALOG_WYKRESOW}")
    print(f"Wyniki CSV zapisano w: {KATALOG_PROJEKTU}")


if __name__ == "__main__":
    main()
