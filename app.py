"""Outils financiers : (1) intérêts simples, (5) emprunts obligataires, (6) portefeuille."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import brentq, minimize

st.set_page_config(page_title="Outils financiers", layout="wide")
st.title("Outils financiers")
st.write("Trois outils reliés entre eux : placer de l'argent, financer un projet par obligations, "
         "puis répartir un capital entre plusieurs placements. Le taux de l'épargne et le rendement "
         "de l'obligation servent de point de départ à l'onglet Portefeuille.")


# ---------------------------- Fonctions ----------------------------
def interets_simples(capital, taux, jours, base):
    return capital * taux * jours / base


def echeancier(montant, taux, n, mode):
    restant = montant
    annuite = montant * taux / (1 - (1 + taux) ** -n) if taux > 0 else montant / n
    rows = []
    for t in range(1, n + 1):
        interet = restant * taux
        amort = annuite - interet if mode == "Annuités constantes" else montant / n
        fin = max(restant - amort, 0.0)
        rows.append([t, restant, interet, amort, interet + amort, fin])
        restant = fin
    return pd.DataFrame(rows, columns=["Année", "Capital début", "Intérêts", "Amortissement", "Annuité", "Capital fin"])


def rendement_actuariel(flux, investi):
    f = lambda y: sum(c / (1 + y) ** (t + 1) for t, c in enumerate(flux)) - investi
    try:
        return brentq(f, -0.9, 5)
    except ValueError:
        return None


def pct(x):
    return f"{x:.2%}"


st.session_state.setdefault("taux_epargne", 2.5)
tab1, tab2, tab3 = st.tabs(["Compte d'épargne", "Emprunt obligataire", "Portefeuille"])

# ---------------------------- 1. Épargne ----------------------------
with tab1:
    st.subheader("Compte d'épargne : intérêts simples")
    st.write("Vous déposez une somme et la banque vous verse des intérêts. En intérêts simples, "
             "ils sont calculés uniquement sur la somme de départ : les intérêts déjà gagnés "
             "ne rapportent pas à leur tour.")

    c1, c2 = st.columns(2)
    capital = c1.number_input("Capital placé (DT)", min_value=0.0, value=10000.0, step=500.0,
                              help="La somme que vous déposez au départ.")
    taux_ep = c1.number_input("Taux annuel (%)", min_value=0.0, max_value=100.0, step=0.25, key="taux_epargne",
                              help="Le taux affiché par la banque, pour une année complète.") / 100
    jours = c2.number_input("Durée du placement (jours)", min_value=1, max_value=3650, value=180)
    base = c2.selectbox("Base de l'année (jours)", [360, 365],
                        help="360 : année commerciale, utilisée en général par les banques. 365 : année civile.")

    interet = interets_simples(capital, taux_ep, jours, base)
    m1, m2 = st.columns(2)
    m1.metric("Intérêts gagnés", f"{interet:,.2f} DT")
    m2.metric("Somme récupérée à la fin", f"{capital + interet:,.2f} DT")
    st.write(f"En plaçant {capital:,.0f} DT à {pct(taux_ep)} pendant {jours} jours, vous gagnez "
             f"{interet:,.2f} DT. Les intérêts sont proportionnels à la durée : "
             f"si vous doublez la durée, vous doublez les intérêts.")

    st.markdown("**Ce que rapporte la même somme selon la durée**")
    durees = [30, 90, 180, 365, 730]
    st.dataframe(pd.DataFrame({
        "Durée (jours)": durees,
        "Intérêts (DT)": [round(interets_simples(capital, taux_ep, d, base), 2) for d in durees],
        "Somme récupérée (DT)": [round(capital + interets_simples(capital, taux_ep, d, base), 2) for d in durees],
    }), hide_index=True)

    with st.expander("Comment c'est calculé"):
        st.write("Intérêts = capital x taux x durée en jours / base. Exemple : 10 000 DT à 2,5 % "
                 "pendant 180 jours sur une base de 360 donnent 10 000 x 0,025 x 180 / 360 = 125 DT.")

# ---------------------------- 2. Emprunt obligataire ----------------------------
with tab2:
    st.subheader("Emprunt obligataire : annuités")
    st.write("Une entreprise qui a besoin de financement peut émettre des obligations. Chaque investisseur "
             "qui en achète lui prête de l'argent, et elle le rembourse chaque année avec des intérêts. "
             "Cet onglet montre, année par année, ce que l'entreprise paie et ce que l'investisseur reçoit.")

    c1, c2 = st.columns(2)
    montant = c1.number_input("Montant total de l'emprunt (DT)", min_value=1000.0, value=100000.0, step=1000.0)
    nominal = c1.number_input("Valeur nominale d'une obligation (DT)", min_value=1.0, value=100.0, step=10.0,
                              help="Le prix d'une obligation à l'origine, sur lequel les intérêts sont calculés.")
    taux_ob = c1.number_input("Taux nominal annuel (%)", min_value=0.0, max_value=50.0, value=6.0, step=0.25,
                              help="Le taux d'intérêt promis aux obligataires.") / 100
    n = c2.number_input("Durée (années)", min_value=1, max_value=40, value=5)
    mode = c2.radio("Mode de remboursement", ["Annuités constantes", "Amortissement constant"],
                    help="Annuités constantes : le même montant chaque année. "
                         "Amortissement constant : la même part du capital chaque année.")
    prix = c2.number_input("Prix d'émission (% du nominal)", min_value=50.0, max_value=150.0, value=100.0, step=0.5,
                           help="100 % : l'obligation est vendue à sa valeur nominale. "
                                "En dessous de 100 %, l'investisseur paie moins et gagne davantage.")

    df_ob = echeancier(montant, taux_ob, int(n), mode)
    y_ob = rendement_actuariel(df_ob["Annuité"].tolist(), montant * prix / 100)
    st.session_state["rend_oblig"] = y_ob

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Obligations émises", f"{montant / nominal:,.0f}")
    m2.metric("1ère annuité", f"{df_ob['Annuité'].iloc[0]:,.2f} DT")
    m3.metric("Intérêts payés au total", f"{df_ob['Intérêts'].sum():,.2f} DT")
    m4.metric("Rendement pour l'investisseur", pct(y_ob) if y_ob is not None else "n/a")

    st.markdown("**Ce que ça veut dire**")
    if mode == "Annuités constantes":
        st.write(f"L'entreprise verse {df_ob['Annuité'].iloc[0]:,.2f} DT chaque année pendant {int(n)} ans. "
                 f"Au début, cette somme sert surtout à payer les intérêts. Au fil du temps, la part "
                 f"de capital remboursé augmente, jusqu'à {df_ob['Amortissement'].iloc[-1]:,.2f} DT la dernière année.")
    else:
        st.write(f"L'entreprise rembourse {montant / int(n):,.2f} DT de capital chaque année. Les intérêts "
                 f"baissent avec le capital restant dû : l'annuité passe de {df_ob['Annuité'].iloc[0]:,.2f} DT "
                 f"la première année à {df_ob['Annuité'].iloc[-1]:,.2f} DT la dernière.")
    if y_ob is not None:
        if prix < 100:
            st.write(f"Comme l'obligation est vendue sous sa valeur nominale, l'investisseur gagne {pct(y_ob)} "
                     f"par an, plus que le taux nominal de {pct(taux_ob)}.")
        elif prix > 100:
            st.write(f"Comme l'obligation est vendue au-dessus de sa valeur nominale, l'investisseur gagne "
                     f"{pct(y_ob)} par an, moins que le taux nominal de {pct(taux_ob)}.")
        else:
            st.write(f"L'obligation est vendue à sa valeur nominale : le rendement de l'investisseur "
                     f"est égal au taux nominal, soit {pct(y_ob)}.")

    st.markdown("**Tableau d'amortissement**")
    st.dataframe(df_ob.style.format({c: "{:,.2f}" for c in df_ob.columns[1:]}), hide_index=True, width="stretch")

    with st.expander("Comment c'est calculé"):
        st.write("Intérêts d'une année = capital restant dû x taux. Amortissement = annuité - intérêts. "
                 "Avec annuités constantes, l'annuité vaut D x i / (1 - (1 + i)^-n), où D est le montant "
                 "emprunté, i le taux et n le nombre d'années. Le rendement de l'investisseur est le taux "
                 "qui rend la somme versée à l'achat égale à la valeur actuelle de tout ce qu'il reçoit ensuite.")

# ---------------------------- 3. Portefeuille ----------------------------
with tab3:
    st.subheader("Gestion et optimisation du portefeuille")
    st.write("Répartir son argent entre plusieurs placements permet de réduire le risque sans renoncer "
             "à tout le rendement, parce que les placements ne baissent pas tous en même temps. "
             "Cet onglet cherche le meilleur mélange pour votre capital et votre tolérance au risque.")

    rf = st.session_state["taux_epargne"] / 100
    y_ob = st.session_state.get("rend_oblig") or 0.05
    st.write(f"Point de départ repris des autres onglets : le compte d'épargne rapporte {pct(rf)} sans risque, "
             f"et l'obligation rapporte {pct(y_ob)}.")

    st.markdown("**Vos placements** (modifiez les valeurs ou ajoutez une ligne)")
    base_df = pd.DataFrame({
        "Actif": ["Actions A", "Actions B", "Immobilier", "Obligation"],
        "Rendement (%)": [9.0, 7.0, 6.0, round(y_ob * 100, 2)],
        "Volatilité (%)": [18.0, 14.0, 10.0, 4.0],
    })
    df = st.data_editor(base_df, num_rows="dynamic", hide_index=True, key=f"actifs_{y_ob:.4f}").dropna()
    df = df[df["Volatilité (%)"] > 0]
    st.caption("Rendement : ce que vous espérez gagner par an. Volatilité : de combien le placement peut "
               "s'écarter de ce rendement d'une année à l'autre. Plus elle est haute, plus le placement est risqué.")

    c1, c2, c3 = st.columns(3)
    somme = c1.number_input("Montant à investir (DT)", min_value=1000.0, value=50000.0, step=1000.0)
    rho = c2.slider("Corrélation entre les actifs", 0.0, 0.95, 0.3, 0.05,
                    help="0 : les actifs évoluent indépendamment. Proche de 1 : ils montent et baissent ensemble, "
                         "donc diversifier protège moins.")
    A = c3.slider("Aversion au risque", 1.0, 10.0, 4.0, 0.5,
                  help="1 : vous acceptez de grosses variations pour viser un meilleur rendement. "
                       "10 : vous préférez la sécurité.")

    if len(df) < 2:
        st.warning("Renseignez au moins 2 actifs avec une volatilité positive.")
        st.stop()

    noms = df["Actif"].astype(str).tolist()
    mu = df["Rendement (%)"].to_numpy(float) / 100
    sig = df["Volatilité (%)"].to_numpy(float) / 100
    k = len(df)
    corr = np.full((k, k), rho)
    np.fill_diagonal(corr, 1.0)
    cov = np.outer(sig, sig) * corr
    var = lambda w: w @ cov @ w
    w0 = np.ones(k) / k

    def opt(obj, extra=()):
        cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}, *extra]
        return minimize(obj, w0, method="SLSQP", bounds=[(0, 1)] * k, constraints=cons).x

    w_min = opt(var)
    w_tan = opt(lambda w: -(w @ mu - rf) / np.sqrt(var(w)))
    cibles = np.linspace(w_min @ mu, mu.max(), 40)
    front = [opt(var, [{"type": "eq", "fun": lambda w, t=t: w @ mu - t}]) for t in cibles]
    f_ret = [w @ mu for w in front]
    f_vol = [np.sqrt(var(w)) for w in front]

    r_min, s_min = w_min @ mu, np.sqrt(var(w_min))
    r_tan, s_tan = w_tan @ mu, np.sqrt(var(w_tan))
    sharpe = (r_tan - rf) / s_tan
    y = float(np.clip((r_tan - rf) / (A * s_tan**2), 0, 1)) if r_tan > rf else 0.0
    r_rec, s_rec = (1 - y) * rf + y * r_tan, y * s_tan
    poids = np.r_[1 - y, y * w_tan]

    st.markdown("### Résultat")
    if r_tan <= rf:
        st.write("Aucun de ces placements ne rapporte plus que le compte d'épargne. Dans ce cas, "
                 "prendre du risque n'a pas d'intérêt et tout le capital reste sur l'épargne.")
    else:
        top = sorted(zip(noms, w_tan), key=lambda p: -p[1])
        detail = ", ".join(f"{nom} {w:.0%}" for nom, w in top if w >= 0.005)
        st.write(f"Avec votre niveau d'aversion au risque ({A:g}/10), il est conseillé de placer "
                 f"{y:.0%} de votre capital ({y * somme:,.0f} DT) en actifs risqués et {1 - y:.0%} "
                 f"({(1 - y) * somme:,.0f} DT) sur le compte d'épargne. "
                 f"Dans la part risquée, le meilleur équilibre entre rendement et risque est : {detail}.")
        st.write(f"Résultat attendu : {pct(r_rec)} par an, soit environ {r_rec * somme:,.0f} DT sur {somme:,.0f} DT, "
                 f"avec une volatilité de {pct(s_rec)}. Ce sont des moyennes : une année donnée, le résultat réel "
                 f"peut être plus haut ou plus bas.")

    fig = go.Figure()
    fig.add_scatter(x=np.array(f_vol) * 100, y=np.array(f_ret) * 100, mode="lines", name="Meilleurs mélanges possibles")
    xs = np.array([0, s_tan * 1.6])
    fig.add_scatter(x=xs * 100, y=(rf + sharpe * xs) * 100, mode="lines", name="Mélange avec l'épargne", line=dict(dash="dash"))
    fig.add_scatter(x=sig * 100, y=mu * 100, mode="markers+text", text=noms, textposition="top center", name="Chaque actif seul")
    fig.add_scatter(x=[s_min * 100], y=[r_min * 100], mode="markers", name="Risque minimal", marker=dict(size=11, symbol="diamond"))
    fig.add_scatter(x=[s_tan * 100], y=[r_tan * 100], mode="markers", name="Meilleur rendement par unité de risque", marker=dict(size=12, symbol="star"))
    fig.add_scatter(x=[s_rec * 100], y=[r_rec * 100], mode="markers", name="Votre portefeuille", marker=dict(size=11, symbol="square"))
    fig.update_layout(xaxis_title="Risque (volatilité, %)", yaxis_title="Rendement espéré (%)", height=450, margin=dict(t=20))

    left, right = st.columns([3, 2])
    left.plotly_chart(fig, width="stretch")
    left.caption("Plus un point est haut, plus il rapporte. Plus il est à gauche, moins il est risqué. "
                 "La courbe montre les meilleurs mélanges possibles : en dessous, on peut faire mieux.")
    with right:
        st.markdown("**Votre répartition**")
        st.dataframe(pd.DataFrame({
            "Placement": ["Épargne (sans risque)"] + noms,
            "Part (%)": np.round(poids * 100, 1),
            "Montant (DT)": np.round(poids * somme, 0),
        }), hide_index=True, width="stretch")

    st.markdown("**Comparaison de trois stratégies**")
    lignes = [("Prudence maximale (risque minimal)", r_min, s_min),
              ("Tout en actifs risqués, bien équilibrés", r_tan, s_tan),
              ("Votre portefeuille (avec épargne)", r_rec, s_rec)]
    st.dataframe(pd.DataFrame({
        "Stratégie": [l[0] for l in lignes],
        "Rendement espéré": [pct(l[1]) for l in lignes],
        "Risque": [pct(l[2]) for l in lignes],
        "Gain annuel espéré (DT)": [f"{l[1] * somme:,.0f}" for l in lignes],
        "Ratio de Sharpe": [f"{(l[1] - rf) / l[2]:.2f}" if l[2] > 0 else "-" for l in lignes],
    }), hide_index=True, width="stretch")

    with st.expander("Comment lire ces résultats"):
        st.write("Le ratio de Sharpe mesure le rendement gagné au-dessus de l'épargne pour chaque point de risque pris : "
                 "plus il est élevé, mieux le risque est payé. La part investie en actifs risqués vaut "
                 "(rendement du mélange risqué - taux de l'épargne) / (aversion x variance du mélange), "
                 "limitée entre 0 % et 100 %. Les rendements et volatilités saisis sont des hypothèses : "
                 "le résultat vaut ce que valent ces hypothèses, et ne constitue pas un conseil en investissement.")
