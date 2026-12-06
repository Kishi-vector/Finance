from datetime import date, timedelta

import numpy as np
import pandas as pd
import streamlit as st
from scipy.optimize import brentq

pct = lambda x: f"{x:.2%}"


def date_valeur(d, versement, quinzaine, jd, jr):
    if not quinzaine:
        return d + timedelta(days=jd) if versement else d - timedelta(days=jr)
    if not versement:
        return d.replace(day=16 if d.day >= 16 else 1)
    if d.day in (1, 16):
        return d
    return d.replace(day=16) if d.day < 16 else (d.replace(day=1) + timedelta(days=32)).replace(day=1)


def fins_trimestre(debut, arret):
    fins = [date(y, m, j) for y in range(debut.year, arret.year + 1)
            for m, j in ((3, 31), (6, 30), (9, 30), (12, 31))]
    return [e for e in fins if debut < e < arret] + [arret]


def tableau_compte(ops, solde0, debut, arret, taux, base, tximp, quinzaine, jd, jr):
    attente = sorted(((s, d, max(date_valeur(d, s == "Versement", quinzaine, jd, jr), debut),
                       m if s == "Retrait" else 0.0, m if s == "Versement" else 0.0) for s, d, m in ops),
                     key=lambda l: l[2])
    depart = [("Solde initial", debut, debut, 0.0, solde0)] if solde0 > 0 else []
    solde, rows, recap = 0.0, [], []
    fins = fins_trimestre(debut, arret)

    def ligne(src, dop, dv, deb, cred, nj):
        nonlocal solde
        solde += cred - deb
        sc, sd = max(solde, 0.0), max(-solde, 0.0)
        nc = sc * nj
        ic = nc * taux / base
        imp = ic * tximp / 100
        return [src, f"{dop:%d/%m/%Y}", f"{dv:%d/%m/%Y}", deb or np.nan, cred or np.nan, sd, sc, nj, taux * 100,
                nc, ic, tximp, imp, ic - imp, cred if src == "Capitalisation IC" else np.nan]

    for j, fin in enumerate(fins):
        prise = lambda l: j == len(fins) - 1 or l[2] < fin
        seg = sorted(depart + [l for l in attente if prise(l)], key=lambda l: l[2])
        attente = [l for l in attente if not prise(l)]
        seg_rows = [ligne(*l, max((min(suiv, fin) - l[2]).days, 0))
                    for l, suiv in zip(seg, [x[2] for x in seg[1:]] + [fin])]
        rows += seg_rows
        nc_s, ic_s, imp_s, net_s = (sum(r[k] for r in seg_rows) for k in (9, 10, 12, 13))
        recap.append([f"{fin:%d/%m/%Y}", nc_s, ic_s, imp_s, net_s, solde + net_s])
        depart = [("Capitalisation IC", fin, fin, 0.0, net_s)]
    rows.append(ligne(*depart[0], 0))  

    cols = ["Source", "Dop", "Dv", "D", "C", "SD", "SC", "NjC", "TxC", "NC", "IC", "TxImpC", "ImpC", "IC_net", "Cap_IC"]
    df = pd.DataFrame(rows, columns=cols)
    s = df[["NC", "IC", "ImpC", "IC_net", "Cap_IC"]].sum()
    df.loc[len(df)] = ["Total", "", "", *[np.nan] * 6, s.NC, s.IC, np.nan, s.ImpC, s.IC_net, s.Cap_IC]
    recap_df = pd.DataFrame(recap, columns=["Arrêté le", "NC", "IC", "ImpC", "IC_net", "Solde après capitalisation"])
    return df, recap_df, solde, s.IC, s.ImpC, s.IC_net


def table_oblig(N, VN, VR, i, n, mode):
    r, k = VN * i / VR, np.arange(n + 1)
    if mode == "In fine":
        cum = np.where(k == n, N, 0)
    elif mode.startswith("Annuités") and r > 0:
        cum = N * ((1 + r) ** k - 1) / ((1 + r) ** n - 1)
    else:
        cum = N * k / n
    M = np.floor(cum + 0.5).astype(int)  # titres amortis cumulés
    m, Np = np.diff(M), N - M[:-1]
    interets, amort = Np * VN * i, m * VR
    return pd.DataFrame({"Année": k[1:], "Titres en circulation": Np, "Capital restant dû": Np * VN,
                         "Intérêts": interets, "Titres amortis": m, "Amortissement": amort,
                         "Annuité": interets + amort})


def rendement_actuariel(flux, investi):
    try:
        return brentq(lambda y: sum(c / (1 + y) ** (t + 1) for t, c in enumerate(flux)) - investi, -0.9, 5)
    except ValueError:
        return None


st.set_page_config(page_title="Outils financiers", layout="wide")
st.title("Outils financiers")
st.write("Deux outils : placer de l'argent sur un compte d'épargne, puis financer un projet par obligations.")
tab1, tab2 = st.tabs(["Compte d'épargne", "Emprunt obligataire"])

with tab1:
    st.subheader("Compte d'épargne : intérêts simples")
    st.write("Vous déposez et retirez de l'argent, et la banque vous verse des intérêts. En intérêts simples, "
             "ils sont calculés sur le solde créditeur, jour par jour, à partir de la date de valeur de chaque "
             "opération (et non de sa date réelle). Les intérêts nets sont ajoutés au compte à chaque fin de trimestre.")

    c1, c2, c3 = st.columns(3)
    taux_ep = c1.number_input("Taux créditeur annuel (%)", 0.0, 100.0, 2.5, 0.25,
                              help="Le taux affiché par la banque, pour une année complète.") / 100
    base = c1.selectbox("Base de l'année (jours)", [360, 365],
                        help="360 : année commerciale, utilisée en général par les banques. 365 : année civile.")
    debut = c2.date_input("Début de la période", date(2026, 7, 1), format="DD/MM/YYYY")
    arret = c2.date_input("Date d'arrêté du compte", date(2026, 9, 30), format="DD/MM/YYYY")
    solde0 = c3.number_input("Solde au début de la période (DT)", 0.0, value=10000.0, step=500.0)
    tximp = c3.number_input("Impôt sur les intérêts (%)", 0.0, 100.0, 20.0, 1.0,
                            help="Retenue à la source sur les intérêts (0 si exonéré).")

    r1, r2, r3 = st.columns(3)
    quinzaine = r1.radio("Règle des dates de valeur", ["Quinzaine (1er et 16 du mois)", "Jours fixes"],
                         help="Quinzaine : un versement produit des intérêts à partir du 1er ou du 16 qui suit, "
                              "un retrait cesse d'en produire le 1er ou le 16 qui précède. "
                              "Jours fixes : on décale la date de quelques jours.").startswith("Quinzaine")
    jd = jr = 0
    if not quinzaine:
        jd = r2.number_input("Jours de valeur après un versement", 0, 15, 1)
        jr = r3.number_input("Jours de valeur avant un retrait", 0, 15, 1)

    st.markdown("**Opérations** (ajoutez, modifiez ou supprimez des lignes)")
    ed = st.data_editor(
        pd.DataFrame({"Sens": ["Versement", "Versement", "Retrait", "Versement"],
                      "Date": [date(2026, 7, 5), date(2026, 7, 20), date(2026, 8, 12), date(2026, 9, 3)],
                      "Montant (DT)": [3000.0, 1500.0, 1000.0, 2000.0]}),
        num_rows="dynamic", hide_index=True, key="ops_epargne",
        column_config={"Sens": st.column_config.SelectboxColumn("Sens", options=["Versement", "Retrait"]),
                       "Date": st.column_config.DateColumn("Date de l'opération", format="DD/MM/YYYY"),
                       "Montant (DT)": st.column_config.NumberColumn(min_value=0.0, step=100.0)},
    ).dropna()
    ops = list(zip(ed["Sens"], pd.to_datetime(ed["Date"]).dt.date, ed["Montant (DT)"].astype(float)))
    valides = [o for o in ops if debut <= o[1] <= arret]
    if len(valides) < len(ops):
        st.info(f"{len(ops) - len(valides)} opération(s) hors de la période ignorée(s).")

    if arret <= debut:
        st.warning("La date d'arrêté doit être après le début de la période.")
    else:
        df_c, recap, solde_fin, ic_tot, imp_tot, net_tot = tableau_compte(
            valides, solde0, debut, arret, taux_ep, base, tximp, quinzaine, jd, jr)
        if (df_c["SD"] > 0).any():
            st.warning("Le solde devient débiteur à certains moments (retrait supérieur au solde) : "
                       "il ne produit alors aucun intérêt créditeur.")

        st.markdown(f"**Tableau de compte au {arret:%d/%m/%Y}**")
        fmt = {c: "{:,.3f}" for c in ["D", "C", "SD", "SC", "NC", "IC", "ImpC", "IC_net", "Cap_IC"]}
        fmt.update({"NjC": "{:.0f}", "TxC": "{:.2f}", "TxImpC": "{:.2f}"})
        st.dataframe(df_c.style.format(fmt, na_rep=""), hide_index=True, width="stretch")
        st.caption("Dop : date de l'opération. Dv : date de valeur. D : débit (retrait). C : crédit (versement). "
                   "SD / SC : solde débiteur / créditeur. NjC : nombre de jours où ce solde reste en place. "
                   "TxC : taux créditeur. NC : nombres créditeurs (SC x NjC). IC : intérêts créditeurs. "
                   "TxImpC / ImpC : taux et montant de l'impôt. IC_net : intérêts nets. Cap_IC : intérêts nets "
                   "ajoutés au solde en fin de trimestre (31/03, 30/06, 30/09, 31/12) et à la date d'arrêté ; "
                   "ils produisent des intérêts à leur tour au trimestre suivant.")

        st.markdown("**Récapitulatif par trimestre**")
        st.dataframe(recap.style.format({c: "{:,.3f}" for c in recap.columns[1:]}), hide_index=True, width="stretch")

        for col, (label, val) in zip(st.columns(4), [("Intérêts bruts", ic_tot), ("Impôt", imp_tot),
                                                     ("Intérêts nets", net_tot), ("Solde après capitalisation", solde_fin)]):
            col.metric(label, f"{val:,.3f} DT")
        st.write(f"Du {debut:%d/%m/%Y} au {arret:%d/%m/%Y}, le compte rapporte {ic_tot:,.3f} DT d'intérêts bruts, "
                 f"soit {net_tot:,.3f} DT nets après impôt : le solde passe de {solde_fin - net_tot:,.3f} DT "
                 f"à {solde_fin:,.3f} DT.")

    with st.expander("Comment c'est calculé"):
        st.write("1. Chaque opération reçoit une date de valeur (Dv), et les lignes sont classées par Dv. "
                 "2. Après chaque ligne, on calcule le solde. 3. NjC est le nombre de jours entre cette Dv "
                 "et la suivante (ou la fin de période). 4. NC = solde créditeur x NjC. "
                 "5. IC = NC x taux / base, par exemple 10 000 DT à 2,5 % pendant 180 jours sur 360 jours : "
                 "NC = 10 000 x 180 = 1 800 000 et IC = 1 800 000 x 0,025 / 360 = 125 DT. "
                 "6. IC_net = IC - impôt, capitalisé à chaque fin de trimestre. "
                 "Un solde débiteur ne produit pas d'intérêts créditeurs.")

    with st.expander("Calcul rapide sans dates"):
        q1, q2 = st.columns(2)
        cap_q = q1.number_input("Capital (DT)", 0.0, value=10000.0, step=500.0)
        jours_q = q2.number_input("Durée (jours)", 1, 3650, 180)
        i_q = cap_q * taux_ep * jours_q / base
        st.write(f"Intérêts : {i_q:,.2f} DT. Somme récupérée : {cap_q + i_q:,.2f} DT.")

with tab2:
    st.subheader("Emprunt obligataire")
    st.write("Une entreprise qui a besoin de financement émet des obligations. Chaque investisseur qui en achète "
             "lui prête de l'argent : elle lui verse chaque année des intérêts (calculés sur la valeur nominale) "
             "et rembourse chaque année un certain nombre de titres, à leur valeur de remboursement.")

    c1, c2 = st.columns(2)
    montant = c1.number_input("Montant de l'emprunt (DT)", 1000.0, value=500000.0, step=10000.0,
                              help="Nombre d'obligations émises x valeur nominale.")
    VN = c1.number_input("Valeur nominale d'une obligation (DT)", 1.0, value=100.0, step=10.0,
                         help="Les intérêts sont calculés dessus : intérêt par titre = nominal x taux.")
    VR = c1.number_input("Valeur de remboursement (DT)", 1.0, value=125.0, step=5.0,
                         help="Prix auquel chaque titre est remboursé. Au-dessus du nominal : prime de remboursement.")
    i_ob = c2.number_input("Taux nominal annuel (%)", 0.0, 50.0, 10.0, 0.25) / 100
    n = c2.number_input("Durée (années)", 1, 40, 20)
    mode = c2.radio("Mode de remboursement", ["Amortissements constants", "Annuités constantes", "In fine"],
                    help="Amortissements constants : le même nombre de titres remboursés chaque année. "
                         "Annuités constantes : annuités à peu près égales (le nombre de titres remboursés "
                         "augmente chaque année, et c'est un nombre entier, d'où le « à peu près »). "
                         "In fine : seuls les intérêts sont payés chaque année, tous les titres sont "
                         "remboursés la dernière année.")
    prix = c2.number_input("Prix d'émission (% du nominal)", 50.0, 150.0, 100.0, 0.5,
                           help="100 % : l'obligation est vendue à sa valeur nominale. "
                                "Sert au calcul du rendement de l'investisseur.")

    N = max(round(montant / VN), 1)
    df_ob = table_oblig(N, VN, VR, i_ob, n, mode)
    ann = df_ob["Annuité"]
    y_ob = rendement_actuariel(ann.tolist(), N * VN * prix / 100)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Obligations émises", f"{N:,}", help=f"Capital : {N * VN:,.0f} DT")
    m2.metric("1ère annuité", f"{ann.iloc[0]:,.2f} DT")
    m3.metric("Intérêts payés au total", f"{df_ob['Intérêts'].sum():,.2f} DT")
    m4.metric("Rendement de l'investisseur", pct(y_ob) if y_ob is not None else "n/a")

    st.markdown("**Ce que ça veut dire**")
    if mode.startswith("Annuités"):
        st.write(f"L'entreprise verse des annuités presque constantes, de {ann.min():,.0f} à {ann.max():,.0f} DT. "
                 f"Le nombre de titres remboursés chaque année augmente d'environ {pct(VN * i_ob / VR)} par an : "
                 f"{df_ob['Titres amortis'].iloc[0]:,} la première année, {df_ob['Titres amortis'].iloc[-1]:,} la dernière.")
    elif mode == "In fine":
        st.write(f"L'entreprise paie seulement {ann.iloc[0]:,.0f} DT d'intérêts chaque année, puis rembourse "
                 f"les {N:,} titres à {VR:,.0f} DT la dernière année : l'annuité finale est de {ann.iloc[-1]:,.0f} DT.")
    else:
        st.write(f"L'entreprise rembourse environ {N / n:,.0f} titres par an, soit {N / n * VR:,.0f} DT. "
                 f"Les intérêts baissent avec le nombre de titres en circulation : l'annuité passe de "
                 f"{ann.iloc[0]:,.0f} DT à {ann.iloc[-1]:,.0f} DT.")
    if y_ob is not None:
        st.write(f"Un investisseur qui paie {prix:g} % du nominal, touche les intérêts et se fait rembourser à "
                 f"{VR:,.0f} DT par titre gagne {pct(y_ob)} par an, pour un taux nominal de {pct(i_ob)}. "
                 f"L'écart vient du prix d'émission et de la prime de remboursement (VR - VN).")

    st.markdown("**Tableau d'amortissement**")
    aff = df_ob.astype({"Année": str})
    aff.loc[len(aff)] = ["Total", np.nan, np.nan, *df_ob[["Intérêts", "Titres amortis", "Amortissement", "Annuité"]].sum()]
    st.dataframe(aff.style.format({c: "{:,.2f}" for c in aff.columns[2:]} | {"Titres en circulation": "{:,.0f}",
                                                                              "Titres amortis": "{:,.0f}"}, na_rep=""),
                 hide_index=True, width="stretch")
    st.download_button("Télécharger le tableau (CSV)",
                       df_ob.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                       "tableau_amortissement.csv", "text/csv")

    if n > 1:
        st.markdown("**Remboursement par anticipation**")
        p = st.slider("Après le paiement de l'annuité n°", 1, int(n) - 1, min(17, int(n) - 1))
        futures = ann.iloc[p:].to_numpy()
        s_va = ann.iloc[p - 1] + (futures / (1 + i_ob) ** np.arange(1, len(futures) + 1)).sum()
        s_vr = ann.iloc[p - 1] + df_ob["Titres en circulation"].iloc[p] * VR
        a1, a2 = st.columns(2)
        a1.metric("À payer : annuités actualisées", f"{s_va:,.3f} DT")
        a2.metric("À payer : titres rachetés à VR", f"{s_vr:,.3f} DT")
        st.write(f"Après la {p}e annuité, il reste {df_ob['Titres en circulation'].iloc[p]:,} titres en circulation. "
                 f"Premier montant : l'annuité de l'année {p} plus la valeur actuelle, au taux nominal, des annuités "
                 f"restantes. Second montant : l'annuité de l'année {p} plus les titres restants remboursés à "
                 f"{VR:,.0f} DT chacun.")

    with st.expander("Comment c'est calculé"):
        st.write("Intérêts de l'année = titres en circulation x valeur nominale x taux. "
                 "Amortissement = titres amortis x valeur de remboursement. Annuité = intérêts + amortissement. "
                 "Avec annuités constantes, le nombre de titres amortis est en progression géométrique de raison "
                 "1 + r, où r = (valeur nominale x taux) / valeur de remboursement, et "
                 "m1 = N x r / ((1 + r)^n - 1). Les cumuls sont arrondis pour garder des nombres entiers de titres "
                 "dont la somme fait N. En in fine, aucun titre n'est amorti avant la dernière année, où les N "
                 "titres sont remboursés d'un coup. Le rendement de l'investisseur est le taux qui rend la somme versée à "
                 "l'achat égale à la valeur actuelle de tout ce qu'il reçoit ensuite.")
