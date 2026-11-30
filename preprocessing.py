import numpy as np
import pandas as pd



def prep(df):
    """
    Prépare les données en calculant la distance au prix au touch.

    Input:
        df (pd.DataFrame): Jeu de données contenant les colonnes ``obs_id``,
            ``side``, ``ask``, ``bid`` et ``price``.

    Output:
        pd.DataFrame: Données triées avec la colonne ``dist_touch`` ajoutée.

    But:
        Calculer la distance entre le prix observé et le prix au touch, puis
        vérifier que chaque fenêtre contient exactement 100 lignes.
    """
    
    df = df.sort_values('obs_id', kind='stable').reset_index(drop=True)
    touch = np.where(df['side'] == 'A', df['ask'], df['bid'])
    df['dist_touch'] = df['price'] - touch
    assert (df.groupby('obs_id').size() == 100).all(), \
        "Toutes les fenêtres doivent avoir 100 lignes"

    return df

def window_flags(df,FLAGS):
    """
    Agrège les indicateurs d'anomalies au niveau de chaque fenêtre.

    Input:
        df (pd.DataFrame): Jeu de données contenant les colonnes ``obs_id``,
            ``ask``, ``bid``, ``bid_size``, ``ask_size``, ``price``, ``side``
            et ``dist_touch``.
        FLAGS (list[str]): Noms des drapeaux à agréger.

    Output:
        pd.DataFrame: Tableau indexé par ``obs_id`` indiquant, pour chaque
        drapeau demandé, si au moins une ligne de la fenêtre le présente.

    But:
        Produire une vue globale des anomalies présentes dans chaque fenêtre.
    """
    d = pd.DataFrame({
        'obs_id': df['obs_id'].to_numpy(),
        'f_cross': (df['ask'] < df['bid']).to_numpy(),
        'f_size': ((df['bid_size'] <= 0) | (df['ask_size'] <= 0)).to_numpy(),
        'f_price': (df['price'].abs() > 10000).to_numpy(),
        'f_badb': (
            (df['side'] == 'B') & (df['dist_touch'] > 1)
        ).to_numpy(),
    })

    return d.groupby('obs_id')[FLAGS].any()

def build_features(df, cols=None):
    """
    Construit des caractéristiques agrégées au niveau de chaque fenêtre.

    Input:
        df (pd.DataFrame): Jeu de données contenant les colonnes ``obs_id``
            et les variables numériques et catégorielles à agréger.
        cols (list[str] | None): Colonnes à conserver dans le résultat.
            Si ``None``, toutes les caractéristiques calculées sont retournées.

    Output:
        pd.DataFrame: Tableau indexé par ``obs_id`` contenant les
            caractéristiques calculées pour chaque fenêtre.

    But:
        Résumer les données numériques, les catégories et différents
        indicateurs de chaque fenêtre afin de préparer leur utilisation
        dans un modèle.
    """
    
    g = df.groupby('obs_id')

    num = g[[
        'dist_touch',
        'ask',
        'bid',
        'bid_size',
        'ask_size',
        'flux',
    ]].agg(['mean', 'std', 'min', 'max', 'last'])

    num.columns = ['_'.join(c) for c in num.columns]

    cat = pd.concat([
        pd.crosstab(df['obs_id'], df['action'], normalize='index')
          .add_prefix('act_'),

        pd.crosstab(df['obs_id'], df['side'], normalize='index')
          .add_prefix('side_'),

        pd.crosstab(df['obs_id'], df['venue'], normalize='index')
          .add_prefix('venue_'),
    ], axis=1)

    out = num.join(cat)

    out['n_trades'] = g['trade'].sum()

    out['n_orders'] = g['order_id'].nunique()

    def q(col, qs=(0.05, 0.25, 0.5, 0.75, 0.95)):
        r = g[col].quantile(list(qs)).unstack()

        r.columns = [f'{col}_q{int(x * 100)}' for x in qs]

        return r

    extra = pd.concat([
        q('ask'),
        q('dist_touch'),
        q('flux'),
        q('bid_size'),
        q('ask_size'),
    ], axis=1)

    extra['ask_nunique'] = g['ask'].nunique()

    extra['bid_nunique'] = g['bid'].nunique()

    ids = df['obs_id'].to_numpy()

    asks = df['ask'].to_numpy()

    chg = (asks[1:] != asks[:-1]) & (ids[1:] == ids[:-1])

    extra['ask_changes'] = (
        pd.Series(chg.astype('float32'), index=ids[1:])
          .groupby(level=0)
          .sum()
    )

    tmp = pd.DataFrame({
        'obs_id': ids,

        's_round': (
            df['bid_size'] % 100 == 0
        ).astype('float32').to_numpy(),

        'f_round': (
            df['flux'] % 100 == 0
        ).astype('float32').to_numpy(),

        'd_zero': (
            df['dist_touch'] == 0
        ).astype('float32').to_numpy(),
    })

    extra[[
        'size_round_frac',
        'flux_round_frac',
        'dist_zero_frac',
    ]] = tmp.groupby('obs_id')[[
        's_round',
        'f_round',
        'd_zero',
    ]].mean().to_numpy()

    vs = pd.crosstab(
        df['obs_id'],
        [df['venue'], df['side']],
        normalize='index',
    )

    vs.columns = [f'vs_{venue}_{side}' for venue, side in vs.columns]

    out = out.join(extra).join(vs)

    if cols is not None:
        out = out.reindex(columns=cols, fill_value=0)

    return out.astype('float32')