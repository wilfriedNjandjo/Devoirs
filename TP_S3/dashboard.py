# --- ÉTAPE 1 : IMPORTER LES BIBLIOTHÈQUES ---
import dash
from dash import dcc, html, Input, Output
import plotly.express as px
import pandas as pd

# --- ÉTAPE 2 : CHARGER LES DONNÉES ---
df = px.data.gapminder()
df_afrique = df[df['continent'] == 'Africa']
liste_pays = sorted(df_afrique['country'].unique())

# --- ÉTAPE 3 : CRÉER L'APPLICATION ---
app = dash.Dash(__name__)

# --- COULEURS PERSONNALISÉES ---
COULEUR_FOND = '#f0f4f8'
COULEUR_TITRE = '#1a535c'
COULEUR_CARTE = '#ffffff'

# --- ÉTAPE 4 : LAYOUT ---
app.layout = html.Div([

    # Titre principal
    html.H1("🌍 Dashboard Afrique — Espérance de vie",
            style={
                'textAlign': 'center',
                'color': COULEUR_TITRE,
                'fontFamily': 'Arial',
                'padding': '20px',
                'backgroundColor': '#1a535c',
                'color': 'white',
                'marginBottom': '20px'
            }),

    # Conteneur principal
    html.Div([

        html.Label("Choisissez un pays :",
                   style={'fontWeight': 'bold', 'fontSize': '16px', 'color': '#1a535c'}),

        dcc.Dropdown(
            id='selection-pays',
            options=[{'label': pays, 'value': pays} for pays in liste_pays],
            value='Senegal',
            style={'marginBottom': '20px', 'borderRadius': '8px'}
        ),

        # Graphique 1
        html.Div([
            dcc.Graph(id='graphique-esperance-vie')
        ], style={'backgroundColor': COULEUR_CARTE, 'borderRadius': '10px',
                  'padding': '10px', 'marginBottom': '20px',
                  'boxShadow': '0 2px 8px rgba(0,0,0,0.1)'}),

        # Slider + Carte
        html.Div([
            html.Label("Choisissez une année :",
                       style={'fontWeight': 'bold', 'color': '#1a535c'}),
            dcc.Slider(
                id='slider-annee',
                min=df_afrique['year'].min(),
                max=df_afrique['year'].max(),
                step=5,
                value=df_afrique['year'].max(),
                marks={str(y): str(y) for y in df_afrique['year'].unique()}
            ),
            dcc.Graph(id='carte-afrique')
        ], style={'backgroundColor': COULEUR_CARTE, 'borderRadius': '10px',
                  'padding': '10px', 'marginBottom': '20px',
                  'boxShadow': '0 2px 8px rgba(0,0,0,0.1)'}),

        # Graphique 3
        html.Div([
            dcc.Graph(id='graphique-pib-vie')
        ], style={'backgroundColor': COULEUR_CARTE, 'borderRadius': '10px',
                  'padding': '10px', 'marginBottom': '20px',
                  'boxShadow': '0 2px 8px rgba(0,0,0,0.1)'}),

    ], style={'maxWidth': '1000px', 'margin': '0 auto', 'padding': '0 20px'})

], style={'backgroundColor': COULEUR_FOND, 'minHeight': '100vh', 'fontFamily': 'Arial'})


# --- CALLBACKS ---

@app.callback(
    Output('graphique-esperance-vie', 'figure'),
    Input('selection-pays', 'value')
)
def mettre_a_jour_courbe(pays_choisi):
    donnees_pays = df_afrique[df_afrique['country'] == pays_choisi]
    fig = px.line(donnees_pays,
                  x='year',
                  y='lifeExp',
                  title=f'Espérance de vie — {pays_choisi}',
                  color_discrete_sequence=['#1a535c'])
    fig.update_layout(
        plot_bgcolor='white',
        paper_bgcolor='white',
        font_family='Arial'
    )
    return fig

@app.callback(
    Output('carte-afrique', 'figure'),
    Input('selection-pays', 'value'),
    Input('slider-annee', 'value')
)
def mettre_a_jour_carte(pays_choisi, annee_choisie):
    donnees_annee = df_afrique[df_afrique['year'] == annee_choisie]
    fig = px.choropleth(donnees_annee,
                        locations='iso_alpha',
                        color='lifeExp',
                        hover_name='country',
                        title=f'Espérance de vie en Afrique ({annee_choisie})',
                        color_continuous_scale='Teal')
    fig.update_geos(scope='africa')
    fig.update_layout(paper_bgcolor='white')
    return fig

@app.callback(
    Output('graphique-pib-vie', 'figure'),
    Input('selection-pays', 'value')
)
def mettre_a_jour_scatter(pays_choisi):
    annee_recente = df_afrique['year'].max()
    donnees = df_afrique[df_afrique['year'] == annee_recente]
    fig = px.scatter(donnees,
                     x='gdpPercap',
                     y='lifeExp',
                     size='pop',
                     hover_name='country',
                     title=f'PIB vs Espérance de vie ({annee_recente})',
                     color='lifeExp',
                     color_continuous_scale='Teal')
    fig.update_layout(
        plot_bgcolor='white',
        paper_bgcolor='white',
        font_family='Arial'
    )
    return fig

# --- LANCER ---
if __name__ == '__main__':
    app.run(debug=True)