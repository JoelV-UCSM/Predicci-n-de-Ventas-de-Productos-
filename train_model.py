import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib


def normalize_fat_content(series):
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .replace({
            'low fat': 'Low Fat',
            'lowfat': 'Low Fat',
            'lf': 'Low Fat',
            'regular': 'Regular'
        })
    )

archivo = 'ventas.csv'
df = pd.read_csv(archivo)

print('Columnas:', df.columns.tolist())

# Eliminar filas sin objetivo y normalizar categorías
if 'Item_Outlet_Sales' in df.columns:
    df = df.dropna(subset=['Item_Outlet_Sales'])

if 'Item_Fat_Content' in df.columns:
    df['Item_Fat_Content'] = normalize_fat_content(df['Item_Fat_Content'])

features = [
    'Item_Weight',
    'Item_Visibility',
    'Item_MRP',
    'Outlet_Establishment_Year',
    'Item_Fat_Content',
    'Item_Type',
    'Outlet_Size',
    'Outlet_Location_Type',
    'Outlet_Type'
]

objetivo = 'Item_Outlet_Sales'

X = df[features]
y = df[objetivo]

numeric_features = [
    'Item_Weight',
    'Item_Visibility',
    'Item_MRP',
    'Outlet_Establishment_Year'
]

categorical_features = [
    'Item_Fat_Content',
    'Item_Type',
    'Outlet_Size',
    'Outlet_Location_Type',
    'Outlet_Type'
]

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
])

pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', DecisionTreeRegressor(random_state=42))
])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)

print('\n=== DECISION TREE REGRESSOR ===')
print('MAE:', mean_absolute_error(y_test, y_pred))
print('R2:', r2_score(y_test, y_pred))

joblib.dump(pipeline, 'modelo_ventas.pkl')

print('\nModelo guardado correctamente: modelo_ventas.pkl')