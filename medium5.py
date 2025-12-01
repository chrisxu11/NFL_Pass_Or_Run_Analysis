import nflreadpy as nfl
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

df_polar = nfl.load_pbp(seasons=[2024]) #data is in polar format by default
df = df_polar.to_pandas() 
df = df[df['season_type'] == 'REG']

df_clean = df[(df['pass'] == 1) | (df['rush'] == 1)].copy()
target = 'qb_dropback'

features = [
    'down', 
    'ydstogo', 
    'yardline_100', 
    'wp',         #win probability  
    'game_seconds_remaining', 
    'shotgun', 
    'posteam'     #determines team possession          
]


df_clean = df_clean.dropna(subset=features + [target])
# qb_dropback is already 1 (Pass Intent) or 0 (Run Intent). 
y = df_clean[target] 

# 4. Encoding for Team Names
X = pd.get_dummies(df_clean[features], columns=['posteam'], drop_first=True)

print(f"Features used: {X.shape[1]}")

X_train,X_test,y_train,y_test = train_test_split(X, y, test_size=0.2, random_state=2)

clf = RandomForestClassifier(max_depth=10, random_state=42)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)

print("\n--- Model Performance ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.2%}")
print("\nReport:")
print(classification_report(y_test, y_pred, target_names=['Run', 'Pass']))

results = X_test.copy()
results['Actual'] = y_test
results['Predicted'] = y_pred

# Filter for mistakes
mistakes = results[results['Actual'] != results['Predicted']]

print("\n--- Mistakes Analysis ---")
print(mistakes[['down', 'ydstogo', 'wp', 'shotgun', 'Actual', 'Predicted']].head(5))

importances = pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=False).head(10)

plt.figure(figsize=(10,6))
sns.barplot(x=importances, y=importances.index)
plt.title("Top Factors Predicting Play Call (Intent)")
plt.xlabel("Importance")
plt.show()