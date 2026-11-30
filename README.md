# Nauka o danych I — Zadanie 3

Autor: **Maciej Grochowski**  
Numer albumu: **66190**

## Temat

Projekt realizuje ćwiczenie z regresji na wbudowanym zbiorze **diabetes**
z biblioteki scikit-learn. Skrypt [regresja.py](./regresja.py) wykonuje
porównanie regresji liniowej, Ridge i Lasso, analizę ważności cech,
diagnostykę reszt, porównanie cech surowych i standaryzowanych oraz
porównanie z siecią neuronową PyTorch.

## Zakres analizy

1. Porównanie LinearRegression, Ridge i Lasso na jednym, ustalonym podziale
   trening/test; metryki R², MSE i MAE.
2. Współczynniki standaryzowanego modelu Ridge oraz ważność permutacyjna
   obliczona jako średni wzrost MSE po przetasowaniu cechy. Współczynnik
   opisuje kierunek związku przy pozostałych cechach ustalonych, a ważność
   permutacyjna wpływ cechy na jakość predykcji. Przy współliniowości
   rankingi tych miar mogą się różnić.
3. Histogram reszt regresji liniowej na zbiorze testowym, test Shapiro-Wilka
   i statystyka Durbin-Watsona. p > 0,05 oznacza brak podstaw do odrzucenia
   hipotezy normalności, nie dowód normalności. Wartość DW bliska 2 nie
   wskazuje na silną autokorelację. Zbiór diabetes nie jest szeregiem
   czasowym, więc interpretacja DW jest ostrożna.
4. Porównanie metryk dla surowych i standaryzowanych cech. Standaryzacja
   jest szczególnie ważna dla Ridge i Lasso, ponieważ kara zależy od skali
   współczynników; regresja liniowa bez kary jest zasadniczo niezmiennicza
   na zmianę skali predyktorów.
5. Sieć PyTorch z warstwami ukrytymi 64 i 32 (ReLU) oraz liniowym wyjściem
   jednowymiarowym, uczona w mini-batchach po 32 próbki. Standaryzatory
   dopasowuje się na części uczącej, a predykcje celu przelicza do
   oryginalnej skali przed oceną. Walidacja wewnątrz zbioru treningowego
   służy do wczesnego zatrzymania; test nie bierze udziału w strojeniu.

Wszystkie modele otrzymują identyczny podział `test_size=0.2`,
`random_state=42`. Standaryzator modeli liniowych jest dopasowany wyłącznie
na części treningowej. W porównaniu surowym i standaryzowanym użyto
ustalonych `alpha=1.0` dla Ridge i `alpha=0.1` dla Lasso, bez strojenia
walidacyjnego, dlatego jest to porównanie wpływu skali, a nie optymalnych
konfiguracji modeli.

## Struktura projektu

```text
Zad_3/
├── regresja.py
├── requirements.txt
├── README.md
├── README.txt
├── wykresy/                         # generowane przy uruchomieniu
├── wyniki_modeli_standaryzowane.csv # generowany przy uruchomieniu
├── wyniki_modeli_surowe.csv         # generowany przy uruchomieniu
├── wyniki_modeli_z_siecia.csv       # generowany przy uruchomieniu
├── porownanie_skal.csv              # generowany przy uruchomieniu
├── waznosc_cech.csv                 # generowany przy uruchomieniu
└── reszty_regresji_liniowej.csv     # generowany przy uruchomieniu
```

Wykresy:

- `01_porownanie_modeli.png` — R² modeli standaryzowanych,
- `02_waznosc_cech.png` — współczynniki Ridge i ważność permutacyjna,
- `03_analiza_reszt.png` — histogram reszt i reszty względem predykcji,
- `04_uczenie_sieci.png` — przebieg straty treningowej i walidacyjnej,
- `05_regresja_bmi.png` — regresja liniowa z jedną cechą BMI.

## Wymagania i instalacja

Wymagany jest Python 3.11 lub nowszy oraz pakiety wymienione w
`requirements.txt`. Instalacja w środowisku projektu:

```powershell
python -m pip install -r .\requirements.txt
```

## Uruchomienie

W katalogu `Zad_3` wykonaj:

```powershell
python .\regresja.py
```

Zbiór diabetes jest dostarczany przez scikit-learn, dlatego skrypt nie
pobiera danych z internetu. Wyniki tabelaryczne zapisuje jako pliki CSV,
a wykresy w katalogu `wykresy`.

## Interpretacja

R² bliższe 1 oznacza lepsze dopasowanie względem wariancji celu, a niższe
MSE i MAE oznaczają mniejsze błędy. Współczynniki Ridge są obliczone dla
cech standaryzowanych, więc ich moduły można porównywać między cechami.
Ważność permutacyjna może być ujemna, jeśli przetasowanie przypadkowo
poprawi wynik; cechy współliniowe mogą wzajemnie przejmować informację.
Testy i metryki dotyczą reszt i predykcji testowych w jednym podziale,
więc nie należy traktować ich jako uniwersalnej gwarancji.

## Repozytorium

Pełny projekt jest dostępny w repozytorium GitHub:

[MacieyUBB/Nauka-o-danych-zad-3](https://github.com/MacieyUBB/Nauka-o-danych-zad-3)

