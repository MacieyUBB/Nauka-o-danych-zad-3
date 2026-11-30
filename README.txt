NAUKA O DANYCH I — ZADANIE 3

Autor: Maciej Grochowski
Numer albumu: 66190

TEMAT

Plik regresja.py realizuje ćwiczenie z regresji na zbiorze diabetes
dostarczanym przez scikit-learn. Porównuje regresję liniową, Ridge i Lasso,
bada ważność cech, analizuje reszty, porównuje dane surowe i standaryzowane
oraz zestawia wyniki z siecią neuronową PyTorch.

ZAKRES ANALIZY

1. LinearRegression, Ridge i Lasso na tym samym podziale trening/test;
   metryki R2, MSE i MAE.
2. Standaryzowane współczynniki Ridge i ważność permutacyjna mierzona
   średnim wzrostem MSE po przetasowaniu cechy. Współczynnik pokazuje
   kierunek związku przy pozostałych cechach ustalonych, a permutacja
   wpływ na predykcję. Rankingi mogą różnić się przy współliniowości.
3. Histogram reszt regresji liniowej na teście, Shapiro-Wilk i
   Durbin-Watson. p > 0,05 oznacza brak podstaw do odrzucenia normalności,
   nie dowód normalności. DW bliskie 2 nie wskazuje na silną autokorelację.
   Zbiór nie jest szeregiem czasowym, więc DW należy interpretować ostrożnie.
4. Porównanie metryk dla cech surowych i standaryzowanych. Standaryzacja
   jest ważna dla Ridge i Lasso, bo kara zależy od skali współczynników;
   regresja liniowa bez kary jest zasadniczo niezmiennicza na skalę cech.
5. Sieć PyTorch z warstwami ukrytymi 64 i 32 (ReLU) i liniowym wyjściem.
   Uczy się w mini-batchach po 32 próbki. Wejście i cel są standaryzowane,
   a predykcja celu wraca do oryginalnej skali przed obliczeniem metryk.
   Wczesne zatrzymanie korzysta z walidacji wewnątrz treningu; zbiór testowy
   nie służy do strojenia.

Podział jest wspólny dla modeli: test_size=0.2, random_state=42.
Skaler cech modeli liniowych jest dopasowywany wyłącznie na treningu.
Użyte alpha=1.0 dla Ridge i alpha=0.1 dla Lasso są stałe, nie dobierane
walidacyjnie; porównanie skali nie oznacza porównania optymalnych modeli.

STRUKTURA PROJEKTU

Zad_3/
|-- regresja.py
|-- requirements.txt
|-- README.md
|-- README.txt
|-- wykresy/ (generowane przy uruchomieniu)
|-- wyniki_modeli_standaryzowane.csv (generowany)
|-- wyniki_modeli_surowe.csv (generowany)
|-- wyniki_modeli_z_siecia.csv (generowany)
|-- porownanie_skal.csv (generowany)
|-- waznosc_cech.csv (generowany)
`-- reszty_regresji_liniowej.csv (generowany)

Wykresy w katalogu wykresy:
- 01_porownanie_modeli.png — R2 modeli standaryzowanych,
- 02_waznosc_cech.png — współczynniki Ridge i ważność permutacyjna,
- 03_analiza_reszt.png — histogram i wykres reszt,
- 04_uczenie_sieci.png — strata treningowa i walidacyjna,
- 05_regresja_bmi.png — regresja dla cechy BMI.

WYMAGANIA I INSTALACJA

Python 3.11 lub nowszy. Pakiety są wymienione w requirements.txt.
Instalacja:
python -m pip install -r .\requirements.txt

URUCHOMIENIE

W katalogu Zad_3 wykonaj:
python .\regresja.py

Dane diabetes są dostarczane przez scikit-learn i nie wymagają pobierania.
Skrypt zapisuje wyniki metryk i diagnostyki do CSV oraz wykresy do wykresy.

INTERPRETACJA

R2 bliższe 1 oznacza lepsze dopasowanie, niższe MSE i MAE oznaczają mniejsze
błędy. Moduły współczynników Ridge można porównywać, ponieważ cechy
standaryzowano. Ważność permutacyjna może być ujemna, a współliniowość
może rozdzielać informację między podobne cechy. Wyniki odnoszą się do
jednego podziału i nie gwarantują jakości dla nowych obserwacji.

REPOZYTORIUM

https://github.com/MacieyUBB/Nauka-o-danych-zad-3
