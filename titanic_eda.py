# Titanic Dataset EDA Project


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

df = pd.read_csv("data/train.csv")
print("Dataset Loaded Successfully")


print("\nFirst 5 Rows:\n", df.head())
print("\nDataset Info:\n")
df.info()
print("\nMissing Values:\n", df.isnull().sum())

df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
df.drop(columns=['Cabin'], inplace=True)


print("\nMissing values handled")

os.makedirs("outputs", exist_ok=True)

plt.figure()
sns.countplot(x='Sex', hue='Survived', data=df)
plt.title("Survival by Sex")
plt.savefig("outputs/survival_by_sex.png")
plt.show()

plt.figure()
sns.countplot(x='Pclass', hue='Survived', data=df)
plt.title("Survival by Passenger Class")
plt.savefig("outputs/survival_by_class.png")
plt.show()

plt.figure()
sns.histplot(df['Age'], bins=30, kde=True)
plt.title("Age Distribution")
plt.savefig("outputs/age_distribution.png")
plt.show()

plt.figure()
sns.boxplot(x='Survived', y='Age', data=df)
plt.title("Age vs Survival")
plt.savefig("outputs/age_vs_survival.png")
plt.show()

df['AgeGroup'] = pd.cut(
df['Age'],
bins=[0, 12, 20, 40, 60, 80],
labels=['Child', 'Teen', 'Adult', 'Middle-Aged', 'Senior']
)


plt.figure()
sns.countplot(x='AgeGroup', hue='Survived', data=df)
plt.title("Survival by Age Group")
plt.savefig("outputs/survival_by_age_group.png")
plt.show()

print("\nSurvival Rate by Sex:\n", df.groupby('Sex')['Survived'].mean())
print("\nSurvival Rate by Class:\n", df.groupby('Pclass')['Survived'].mean())

print("\nKEY INSIGHTS")
print("1. Female passengers had significantly higher survival rates.")
print("2. First class passengers survived more than lower classes.")
print("3. Children showed better survival probability.")
print("4. Age and class were strong survival indicators.")
print("5. Handling missing values improved analysis accuracy.")


print("\nEDA Completed Successfully")