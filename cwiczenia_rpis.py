#Cezary Szczepanek grupa 5

import pandas as pd
import numpy as np
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go


#Wczytanie dataset'u
df = sns.load_dataset('mpg')


print(df.describe())
print(df.isnull().sum())

#widzimy ze w kolumnie horsepower mamy pare pustych wartości

"""Ćwiczenie 1: średnie zuzycie paliwa 4-cylindrowych samochodów"""

#wyodrębniamy auta z czterema cylindarmi
considered_cars = df[df['cylinders'] == 4]

#obliczamy średnią
answer1 = considered_cars['mpg'].mean()

print(answer1)

"""Ćwiczenie 2: Rozkład wagi samochodów"""

#przedstawiamy rozkład wagi przy pomocy histogramu
fig1 = px.histogram(df, x = 'weight', title='Rozkład wagi samochodów', labels={'weight' : 'waga (lbs)', 'count':'Liczba samochodów'})
fig1.show()

"""Ćwiczenie 3: Różnica przy zużyciu paliwa między autami z różną liczbą cylindrów"""

#Najpierw zbadam poszczególne statystyki według liczby cylindrów
inf1 = df.groupby('cylinders')['mpg'].agg(['mean','median','count','std'])
print('Statysytki zużycia paliwa według liczby cylindrów: ')
print(inf1)

#Jako że count jest bardzo różny, violin plot powinien dobrze zobrazować rozkład

fig2 = px.violin(df, x = 'cylinders', y = 'mpg', title = 'Rozkład zużycia paliwa względem liczby cylindrów', labels={'cylinders': 'Liczba cylindrów', 'mpg' : 'Zużycie paliwa (mpg)'})

fig2.show()

#WNIOSKI:
# - Im więcej cylindrów, tym gorsze zużycie paliwa (ponieważ mamy mniej mil przejechanych na galon)
# - Samochody 8-cylindrowe zużywają najwięcej paliwa
# - Samochody 4-cylindrowe zużywają najmniej paliwa


"""Ćwiczenie 4: zależność między mocą silnika a jego pojemnością"""

#najpierw usuwamy brakujące wartości dla horsepower
clean_df = df.dropna(subset=['horsepower'])

#Korelacja
correlation = clean_df['horsepower'].corr(clean_df['displacement'])
print(f"\nKorelacja między mocą a pojemnością: {correlation:.3f}")

#pokażemy korelacje przy pomocy scatter plotu
fig3 = px.scatter(clean_df, x = 'horsepower', y = 'displacement', title = 'Zależność między mocą a pojemnością silnika',
                  labels={'horsepower' : 'Moc (HP)', 'displacement' : 'Pojemność'})
fig3.show()

#WNIOSKI
# - Im większa moc, tym większa pojemność silnika
# - Bardzo silna korelacja dodatnia

"""Ćwiczenie 5: Waga samochodu w zależności od regionu oraz inne cechy regionu"""

#statystyki dla wagi auta w zależności od regionu
inf2 = df.groupby('origin')['weight'].agg(['mean','median']) 
print("Statystyki wagi według regionu: ")
print(inf2)

#przedstiawiamy wagę według regionu w boxplocie
fig4 = px.box(df, x = 'origin', y = 'weight', title = 'Waga samochodów według regionu pochodzenia',
              labels={'origin' : 'Region', 'weight' : 'Waga (lbs)'})

fig4.show()

features_by_origin = df.groupby('origin').agg({
    'mpg': 'mean',
    'cylinders' : 'mean',
    'displacement' : 'mean',
    'horsepower' : 'mean',
    'acceleration' : 'mean'
})


print(features_by_origin.round(1))
#z danej tabeli widzimy zależności, np gorsze zużycie paliwa w usa, średnio więcej cylindrów w aucie, większa pojemność silnika itd.

#WNIOSKI
# - Samochody z USA są najcięższe
# - Japońskie samochody są najlżejsze i najbardziej ekonomiczne
# - Region z którego pochodzi auto wpływa na: wagę, zużycie paliwa, liczbę cylindrów, moc

"""Ćwiczenie 6: Podest na który może wjechać 90% samochodów"""

#Obliczamy kwantyle - 5% oraz 95% żeby zmieścić środkowe 90%
w5 = df['weight'].quantile(0.05)
w95 = df['weight'].quantile(0.95)

print(f"Minimalne obciążenie podestu: {w5} lbs")
print(f"Maksymalne obciążenie podestu: {w95} lbs")


#Aby pomieścić 90% najlżejszych samochodów maksymalne obciążenie będzie wynosić:
w90 = df['weight'].quantile(0.9)

#Aby pomieścić 90% najcięższych samochodów minimalne obciążenie będzie wynosić:
w10 = df['weight'].quantile(0.1)

"""Ćwiczenie 7: Trend zużycia paliwa"""

#sprawdzamy statystyki zużycia na rok
mpg_by_year = df.groupby('model_year')['mpg'].agg(['mean','median','count'])
print(mpg_by_year)

#do wykresu
mpg_mean = df.groupby('model_year', as_index=False)['mpg'].agg('mean')

#używamy line plot ponieważ mamy dane w czasie
fig5 = px.line(mpg_mean, x='model_year', y = 'mpg', title='Średnie zużycie paliwa na rok', labels={'model_year' : 'Rok', 'mpg' : 'Zużycie paliwa'})
fig5.show()

#WNIOSKI
# - Widzimy trend wzrostowy - samochody stają się coraz bardziej wydajne
# - Co parę lat średnie mpg wyskakuje w górę, a potem trochę spada i się wyrównuje, co w sumie nie wiem czym może być spowodowane

"""Ćwiczenie 8: Przeciętny samochód"""

print("\nPrzeciętny samochód w zbiorze danych")
print(f"Zużycie paliwa: {df['mpg'].mean().round(2)} +/- {df['mpg'].std().round(2)}")
print(f"Liczba cylindrów: {df['cylinders'].mean().round(2)} +/- {df['cylinders'].std().round(2)}")
print(f"Pojemność silnika: {df['displacement'].mean().round(2)} +/- {df['displacement'].std().round(2)}")
print(f"Moc silnika: {df['horsepower'].mean().round(2)} +/- {df['horsepower'].std().round(2)}")
print(f"Waga: {df['weight'].mean().round(2)} +/- {df['weight'].std().round(2)}")
print(f"Przyspieszenie: {df['acceleration'].mean().round(2)} +/- {df['acceleration'].std().round(2)}")
print(f"Rok produkcji: {df['model_year'].mean().round(1)} średnio, najczęstszy: {df['model_year'].mode()[0]}")
print(f"Region produkcji: {df['origin'].mode()[0]}")






