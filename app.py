"""Tableau de bord de l'investisseur
Sujets traités : (1) intérêts simples / compte d'épargne,
(5) annuités / emprunts obligataires, (6) gestion & optimisation du portefeuille."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import brentq, minimize

st.set_page_config(page_title="Tableau de bord de l'investisseur", layout="wide")
st.title("📊 Tableau de bord de l'investisseur")
st.caption("Épargne (intérêts simples) · Emprunt obligataire (annuités) · Optimisation de portefeuille")


# ---------------------------- Fonctions financières ----------------------------
def interets_simples(capital, taux, jours, base):
    """I = C * t * n / base"""
    return capital * taux * jours / base


def echeancier(montant, taux, n, mode):
    """Tableau d'amortissement (annuités constantes ou amortissement constant)."""
    restant = montant
    annuite = montant * taux / (1 - (1 + taux) ** -n) if taux > 0 else montant / n
    rows = []
    for t in range(1, n + 1):
        interet = restant * taux
        amort = annuite - interet if mode == "Annuités constantes" else montant / n
        fin = max(restant - amort, 0.0)
        rows.append([t, restant, interet, amort, interet + amort, fin])
        restant = fin
    return pd.DataFrame(
        rows, columns=["Année", "Capital début", "Intérêts", "Amortissement", "Annuité", "Capital fin"]
    )


def rendement_actuariel(flux, investi):
    """Taux y tel que somme(flux_t / (1+y)^t) = montant investi."""
    f = lambda y: sum(c / (1 + y) ** (t + 1) for t, c in enumerate(flux)) - investi
    try:
        return brentq(f, -0.9, 5)
    except ValueError:
        return None


st.session_state.setdefault("taux_epargne", 2.5)
tab1, tab2, tab3 = st.tabs(["1️⃣ Compte d'épargne", "2️⃣ Emprunt obligataire", "3️⃣ Portefeuille"])

# ---------------------------- Onglet 1 : épargne ----------------------------
with tab1:
    st.subheader("Compte d'épargne – intérêts simples")
    c1, c2 = st.columns(2)
    capital = c1.number_input("Capital placé (DT)", min_value=0.0, value=10000.0, step=500.0)
    taux_ep = c1.number_input("Taux annuel (%)", min_value=0.0, max_value=100.0, step=0.25, key="taux_epargne") / 100
    jours = c2.number_input("Durée (jours)", min_value=1, max_value=3650, value=180)
    base = c2.selectbox("Base de l'année", [360, 365])

    interet = interets_simples(capital, taux_ep, jours, base)
    m1, m2 = st.columns(2)
    m1.metric("Intérêts acquis", f"{interet:,.2f} DT")
    m2.metric("Valeur acquise", f"{capital + interet:,.2f} DT")

    j = np.linspace(0, jours, 50)
    st.line_chart(pd.DataFrame({"Valeur acquise (DT)": capital + interets_simples(capital, taux_ep, j, base)}, index=j))
    st.info(f"Ce taux de {taux_ep:.2%} sert de **taux sans risque** dans l'onglet Portefeuille.")

# ---------------------------- Onglet 2 : emprunt obligataire ----------------------------
with tab2:
    st.subheader("Emprunt obligataire – annuités")
    c1, c2 = st.columns(2)
    montant = c1.number_input("Montant de l'emprunt (DT)", min_value=1000.0, value=100000.0, step=1000.0)
    taux_ob = c1.number_input("Taux nominal annuel (%)", min_value=0.0, max_value=50.0, value=6.0, step=0.25) / 100
    n = c2.number_input("Durée (années)", min_value=1, max_value=40, value=5)
    mode = c2.radio("Mode de remboursement", ["Annuités constantes", "Amortissement constant"], horizontal=True)
    prix = c1.number_input("Prix d'émission (% du nominal)", min_value=50.0, max_value=150.0, value=100.0, step=0.5)

    df_ob = echeancier(montant, taux_ob, int(n), mode)
    y_ob = rendement_actuariel(df_ob["Annuité"].tolist(), montant * prix / 100)
    st.session_state["rend_oblig"] = y_ob

    m1, m2, m3 = st.columns(3)
    m1.metric("1ère annuité", f"{df_ob['Annuité'].iloc[0]:,.2f} DT")
    m2.metric("Coût total des intérêts", f"{df_ob['Intérêts'].sum():,.2f} DT")
    m3.metric("Rendement actuariel (investisseur)", f"{y_ob:.2%}" if y_ob is not None else "n/a")

    st.dataframe(df_ob.style.format({c: "{:,.2f}" for c in df_ob.columns[1:]}), hide_index=True, width="stretch")
    st.bar_chart(df_ob.set_index("Année")[["Intérêts", "Amortissement"]])

# ---------------------------- Onglet 3 : portefeuille ----------------------------
with tab3:
    st.subheader("Optimisation du portefeuille")
    rf = st.session_state["taux_epargne"] / 100
    y_ob = st.session_state.get("rend_oblig") or 0.05
    st.write(f"Taux sans risque (épargne) : **{rf:.2%}** · Rendement de l'obligation : **{y_ob:.2%}**")

    base_df = pd.DataFrame({
        "Actif": ["Actions A", "Actions B", "Immobilier", "Obligation"],
        "Rendement (%)": [9.0, 7.0, 6.0, round(y_ob * 100, 2)],
        "Volatilité (%)": [18.0, 14.0, 10.0, 4.0],
    })
    st.caption("Modifiez le tableau ou ajoutez des actifs (la ligne « Obligation » vient de l'onglet 2).")
    df = st.data_editor(base_df, num_rows="dynamic", hide_index=True, key=f"actifs_{y_ob:.4f}").dropna()
    c1, c2 = st.columns(2)
    rho = c1.slider("Corrélation entre actifs", 0.0, 0.95, 0.3, 0.05)
    A = c2.slider("Aversion au risque", 1.0, 10.0, 4.0, 0.5)

    if len(df) < 2:
        st.warning("Il faut au moins 2 actifs.")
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
    f_ret = np.array([w @ mu for w in front])
    f_vol = np.array([np.sqrt(var(w)) for w in front])

    W = np.random.default_rng(0).dirichlet(np.ones(k), 2000)
    r_ret = W @ mu
    r_vol = np.sqrt(np.einsum("ij,jk,ik->i", W, cov, W))

    m_t, s_t = w_tan @ mu, np.sqrt(var(w_tan))
    sharpe = (m_t - rf) / s_t
    y = float(np.clip((m_t - rf) / (A * s_t**2), 0, 1)) if m_t > rf else 0.0

    fig = go.Figure()
    fig.add_scatter(x=r_vol * 100, y=r_ret * 100, mode="markers", name="Portefeuilles aléatoires",
                    marker=dict(size=4, opacity=0.3))
    fig.add_scatter(x=f_vol * 100, y=f_ret * 100, mode="lines", name="Frontière efficiente", line=dict(width=3))
    xs = np.array([0, s_t * 1.6])
    fig.add_scatter(x=xs * 100, y=(rf + sharpe * xs) * 100, mode="lines", name="Droite du marché (CML)",
                    line=dict(dash="dash"))
    fig.add_scatter(x=sig * 100, y=mu * 100, mode="markers+text", text=noms, textposition="top center",
                    name="Actifs", marker=dict(size=10))
    fig.add_scatter(x=[np.sqrt(var(w_min)) * 100], y=[w_min @ mu * 100], mode="markers", name="Variance minimale",
                    marker=dict(size=13, symbol="diamond"))
    fig.add_scatter(x=[s_t * 100], y=[m_t * 100], mode="markers", name="Portefeuille tangent",
                    marker=dict(size=14, symbol="star"))
    fig.update_layout(xaxis_title="Risque (écart-type, %)", yaxis_title="Rendement espéré (%)", height=480)

    left, right = st.columns([3, 2])
    left.plotly_chart(fig, width="stretch")

    poids = np.r_[1 - y, y * w_tan]
    labels = ["Épargne (sans risque)"] + noms
    with right:
        st.markdown("#### Allocation recommandée")
        st.dataframe(pd.DataFrame({"Actif": labels, "Poids (%)": np.round(poids * 100, 1)}), hide_index=True)
        st.metric("Rendement espéré", f"{(1 - y) * rf + y * m_t:.2%}")
        st.metric("Risque", f"{y * s_t:.2%}")
        st.metric("Ratio de Sharpe (tangent)", f"{sharpe:.2f}")
    st.plotly_chart(go.Figure(go.Pie(labels=labels, values=poids, hole=0.4)).update_layout(height=320),
                    width="stretch")
