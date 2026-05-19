from flask import Flask, render_template, request
import pandas as pd
import joblib
from datetime import date

app = Flask(__name__)

modelo = joblib.load('modelo_ventas.pkl')

NUMERIC_FIELDS = [
    'Item_Weight',
    'Item_Visibility',
    'Item_MRP',
    'Outlet_Establishment_Year'
]

CATEGORICAL_FIELDS = [
    'Item_Fat_Content',
    'Item_Type',
    'Outlet_Size',
    'Outlet_Location_Type',
    'Outlet_Type'
]

@app.route('/')
def inicio():
    return render_template(
        'index.html',
        categorias_fat=[('Low Fat', 'Bajo en Grasa'), ('Regular', 'Regular')],
        categorias_tipo=[
            ('Dairy', 'Lácteos'),
            ('Soft Drinks', 'Bebidas'),
            ('Meat', 'Carne'),
            ('Fruits and Vegetables', 'Frutas y Verduras'),
            ('Household', 'Hogar'),
            ('Baking Goods', 'Productos de Repostería'),
            ('Snack Foods', 'Snacks'),
            ('Frozen Foods', 'Congelados'),
            ('Breakfast', 'Desayuno'),
            ('Health and Hygiene', 'Salud e Higiene'),
            ('Hard Drinks', 'Bebidas Fuertes')
        ],
        categorias_outlet_size=[('Small', 'Pequeño'), ('Medium', 'Mediano'), ('High', 'Grande')],
        categorias_outlet_location=[('Tier 1', 'Nivel 1'), ('Tier 2', 'Nivel 2'), ('Tier 3', 'Nivel 3')],
        categorias_outlet_type=[
            ('Supermarket Type1', 'Tottus'),
            ('Supermarket Type2', 'Plaza Vea'),
            ('Supermarket Type3', 'Metro'),
            ('Grocery Store', 'Tienda de Abarrotes')
        ]
    )

@app.route('/predecir', methods=['POST'])
def predecir():
    try:
        datos = {}

        current_year = date.today().year
        for campo in NUMERIC_FIELDS:
            valor = request.form.get(campo, '').strip()
            if valor == '':
                return render_template(
                    'resultado.html',
                    error=f'El campo {campo} es obligatorio'
                )
            try:
                val = float(valor)
            except ValueError:
                return render_template('resultado.html', error=f'Valor inválido para {campo}')

            if val < 0:
                return render_template('resultado.html', error=f'El campo {campo} no puede ser negativo')

            if campo == 'Item_Weight' and val == 0:
                return render_template('resultado.html', error='El peso del producto no puede ser cero')

            if campo == 'Outlet_Establishment_Year':
                if int(val) != val:
                    return render_template('resultado.html', error='El año debe ser un número entero válido')
                val = int(val)
                if val <= 0:
                    return render_template('resultado.html', error='El año de establecimiento no puede ser menor o igual a 0')
                if val > current_year:
                    return render_template('resultado.html', error=f'El año de establecimiento no puede ser mayor a {current_year}')

            datos[campo] = val

        for campo in CATEGORICAL_FIELDS:
            valor = request.form.get(campo, '').strip()
            if valor == '':
                if campo == 'Item_Fat_Content':
                    valor = 'Low Fat'
                elif campo == 'Outlet_Size':
                    valor = 'Medium'
                elif campo == 'Outlet_Location_Type':
                    valor = 'Tier 1'
                elif campo == 'Outlet_Type':
                    valor = 'Supermarket Type1'
                else:
                    valor = ''
            datos[campo] = valor

        entrada = pd.DataFrame([datos])
        prediccion = modelo.predict(entrada)[0]

        return render_template('resultado.html', resultado=round(prediccion, 2))
    except Exception as e:
        return render_template('resultado.html', error=str(e))

if __name__ == '__main__':
    app.run(debug=True)