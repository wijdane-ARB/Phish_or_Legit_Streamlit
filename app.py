"""Application Streamlit autonome pour le TP Phish or Legit."""
from pathlib import Path
import json
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from inference import Engine, NAMES, metrics_from_confusion, normalize

ROOT = Path(__file__).resolve().parent
LIME = "#D9F85A"
GRAY = "#7F9188"
INK = "#111315"

st.set_page_config(page_title="Phish or Legit ?", page_icon="🛡️", layout="wide")
st.markdown("""
<style>
.block-container{max-width:1240px;padding-top:2.2rem;padding-bottom:3rem;}
h1,h2,h3{letter-spacing:-.035em;}
[data-testid="stMetric"]{background:#1B1F20;border:1px solid #343C38;border-radius:9px;padding:16px}
[data-testid="stMetricValue"]{color:#D9F85A;}
div[data-testid="stVerticalBlockBorderWrapper"]{border-color:#343C38;}
div[data-testid="stTabs"] button{font-weight:600;}
div[data-testid="stTextArea"] textarea{line-height:1.6;}
.brand{font-size:.77rem;color:#D9F85A;font-weight:700;letter-spacing:.13em;text-transform:uppercase}
.hero{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap}
.hero h1{font-size:3rem;font-weight:800;margin:0}
.hero .accent{color:#D9F85A}
.meta{color:#AEB7B1;font-size:.92rem;margin-top:.35rem}
.rule{height:1px;background:#3E4541;margin:1.1rem 0 1rem}
.decision{font-weight:700;letter-spacing:.015em}
</style>
<div class="brand">Wijdane Aarroub · Master SDIA</div>
<div class="hero"><h1>Phish or <span class="accent">Legit ?</span></h1></div>
<div class="meta">Traitement automatique du langage · MLP, RNN et HMM · avec et sans attention</div>
<div class="rule"></div>
""", unsafe_allow_html=True)


@st.cache_resource
def engine():
    return Engine()


@st.cache_data
def load_results():
    return pd.DataFrame(json.loads((ROOT / "data" / "resultats.json").read_text(encoding="utf-8")))


def pct(value):
    return f"{100 * value:.2f} %" if value is not None else "N/D"


def chart_style(c):
    return c.configure_view(strokeWidth=0).configure_axis(
        labelColor="#B8C0BA", titleColor="#E4E8E2", gridColor="#313A36"
    ).configure_legend(labelColor="#E4E8E2", titleColor="#E4E8E2")


def score_chart(df):
    order = df["Modèle"].tolist()
    base = alt.Chart(df).encode(
        y=alt.Y("Modèle:N", sort=order, title=None, axis=alt.Axis(labelLimit=230)),
        x=alt.X("Score:Q", scale=alt.Scale(domain=[0,1]), axis=alt.Axis(format="%", title="Score positif")),
    )
    bars = base.mark_bar(size=27, cornerRadiusEnd=4).encode(
        color=alt.Color("Décision:N", scale=alt.Scale(domain=["Légitime","Frauduleux"],range=[LIME,"#FF9A8F"]),legend=None),
        tooltip=[alt.Tooltip("Modèle:N"), alt.Tooltip("Score:Q", format=".2%"), alt.Tooltip("Décision:N")],
    )
    rule = alt.Chart(pd.DataFrame({"Seuil":[.5]})).mark_rule(color="#F4F4EE", strokeDash=[5,4]).encode(x="Seuil:Q")
    return chart_style((bars + rule).properties(height=max(150, 43*len(order))))


def attention_chart(prediction, max_tokens):
    values = pd.DataFrame({
        "Position": np.arange(1,len(prediction.tokens)+1),
        "Jeton": list(prediction.tokens),
        "Poids": prediction.weights,
    })
    values = values.nlargest(min(max_tokens,len(values)), "Poids").sort_values("Position")
    values["Libellé"] = values["Position"].astype(str) + " · " + values["Jeton"]
    domain = [0, min(1, max(float(values["Poids"].max())*1.20, 1/len(prediction.tokens)*1.2))]
    base = alt.Chart(values).encode(
        y=alt.Y("Libellé:N",sort=values["Libellé"].tolist(),title=None,axis=alt.Axis(labelLimit=240)),
        x=alt.X("Poids:Q",scale=alt.Scale(domain=domain),axis=alt.Axis(format="%",title="Poids agrégé")),
        tooltip=[alt.Tooltip("Position:Q"),alt.Tooltip("Jeton:N"),alt.Tooltip("Poids:Q",format=".2%")],
    )
    bars=base.mark_bar(color=LIME,cornerRadiusEnd=3,size=13)
    uniform=alt.Chart(pd.DataFrame({"Uniforme":[1/len(prediction.tokens)]})).mark_rule(
        color="#F4F4EE",strokeDash=[4,4]).encode(x="Uniforme:Q")
    return chart_style((bars+uniform).properties(height=max(145,len(values)*23)))


def confusion_chart(row):
    records=[]
    for actual, predicted, key in [("Légitime","Légitime","VN"),("Légitime","Fraude","FP"),
                                   ("Fraude","Légitime","FN"),("Fraude","Fraude","VP")]:
        records.append({"Réel":actual,"Prédit":predicted,"Compte":row[key],"Code":key,
                        "Type":"Correct" if actual==predicted else "Erreur",
                        "Label":f"{row[key]:.2f}  {key}"})
    matrix=pd.DataFrame(records)
    base=alt.Chart(matrix).encode(
        x=alt.X("Prédit:N",sort=["Légitime","Fraude"],title="Prédit",axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Réel:N",sort=["Légitime","Fraude"],title="Réel"),
        tooltip=["Code","Réel","Prédit",alt.Tooltip("Compte:Q",format=".2f")])
    rect=base.mark_rect(stroke=INK,strokeWidth=4).encode(
        color=alt.Color("Type:N",scale=alt.Scale(domain=["Correct","Erreur"],range=["#354A29","#603B39"]),legend=None))
    label=base.mark_text(fontSize=16,fontWeight="bold",color="#F4F4EE").encode(text="Label:N")
    return chart_style((rect+label).properties(height=170))


results = load_results()
tabs = st.tabs(["Analyse d’un message", "Résultats expérimentaux", "Accuracy vs BA"])

with tabs[0]:
    st.subheader("Analyser un message")
    st.caption("Modèles de démonstration · graine 42 · seuil fixe 0,50 · corpus en anglais")
    try:
        detector = engine()
        available = [n for n in NAMES if n in detector.weights]
    except (OSError, ValueError, KeyError) as exc:
        detector = None
        available = []
        st.error(f"Modèles indisponibles : {exc}")

    left,right = st.columns([1.35,1],gap="large")
    with left:
        examples={
            "Message professionnel":"Please review the attached report before the meeting tomorrow",
            "Notification suspecte":"Urgent: unusual activity has been detected on your account. Verify your identity immediately.",
        }
        example_cols=st.columns(2)
        for idx,(name,example) in enumerate(examples.items()):
            if example_cols[idx].button(name,width="stretch"):
                st.session_state["message"]=example
                st.session_state.pop("predictions",None)
        if "message" not in st.session_state:
            st.session_state["message"]=examples["Message professionnel"]
        message=st.text_area("Texte du message",key="message",height=210,max_chars=30000,
                             placeholder="Collez ici le contenu du message…")
        selected=st.multiselect("Variantes à exécuter",options=available,default=available)
        analyze=st.button("Analyser le message",type="primary",width="stretch",disabled=not available or not selected)
        if analyze and detector:
            try:
                predictions=detector.predict(message,selected)
                st.session_state["predictions"]=(message,tuple(selected),predictions)
            except (ValueError,IndexError) as exc:
                st.session_state.pop("predictions",None)
                st.error(str(exc))
        st.caption("Le texte n'est envoyé à aucun service externe. Ne partagez pas de données confidentielles si vous hébergez l’application en ligne.")
    with right:
        st.markdown("#### Modèles disponibles")
        for name in NAMES:
            st.markdown(("🟢 " if name in available else "⚪ ") + name +
                        (" — chargé" if name in available else " — poids alignés à exporter"))
        if any(n not in available for n in NAMES[4:]):
            st.info("Le HMM corrigé est inclus dans les résultats, mais ses poids alignés ne figurent pas dans l’archive initiale. Le notebook fourni exporte ses deux têtes.")
        st.markdown("#### Prétraitement")
        tokens=normalize(message)
        st.metric("Jetons après normalisation",len(tokens),"128 maximum",delta_color="off")
        if detector and tokens:
            unknown=sum(t not in detector.vocab for t in tokens)
            st.caption(f"{unknown}/{len(tokens)} jetons hors vocabulaire ({unknown/len(tokens):.1%}).")
            with st.expander("Voir les jetons"):
                st.code(" · ".join(tokens),language=None)

    saved=st.session_state.get("predictions")
    if saved and saved[0]==message and saved[1]==tuple(selected):
        preds=saved[2]
        if preds:
            st.divider()
            st.subheader("Prédictions")
            df=pd.DataFrame([{"Modèle":p.model,"Score":p.score,"Décision":p.decision} for p in preds])
            st.altair_chart(score_chart(df),width="stretch")
            st.caption("Trait en pointillés : seuil 0,50. Score du modèle, pas probabilité calibrée de fraude.")
            cs=st.columns(min(len(preds),3))
            for i,p in enumerate(preds):
                with cs[i%len(cs)]:
                    st.metric(p.model,pct(p.score),p.decision,delta_color="off")
            st.subheader("Pondération des jetons")
            choice=st.selectbox("Modèle à inspecter",[p.model for p in preds])
            p=next(p for p in preds if p.model==choice)
            if len(p.tokens)>20:
                limit=st.slider("Nombre maximal de positions affichées",5,len(p.tokens),min(20,len(p.tokens)))
            else:
                limit=len(p.tokens)
            st.altair_chart(attention_chart(p,limit),width="stretch")
            st.caption("Trait blanc : moyenne uniforme (1/n). Les poids portent sur les positions encodées et ne prouvent pas la causalité de la prédiction.")
            if limit<len(p.tokens):
                st.caption(f"Les {limit} poids les plus élevés sont affichés sur {len(p.tokens)} positions.")
    elif saved:
        st.caption("Le message ou la sélection a changé. Relancez l’analyse pour actualiser les prédictions.")
    st.warning("Démonstration académique : les scores externes observés sont faibles. Ne jamais utiliser ce résultat seul pour décider de cliquer, ouvrir une pièce jointe ou transmettre des données.")

with tabs[1]:
    st.subheader("Performance des six variantes")
    st.caption("Moyennes observées sur trois graines (42, 123, 2026). Fraude = classe positive.")
    c1,c2,c3=st.columns(3)
    c1.metric("Test interne","3 373","1 249 fraudes",delta_color="off")
    c2.metric("Benchmark externe","40","20 menaces · 20 légitimes",delta_color="off")
    c3.metric("Meilleure BA externe","58,33 %","HMM + attention",delta_color="off")
    col1,col2=st.columns([1,2])
    metric=col1.selectbox("Métrique",["BA","Exactitude","F1","Rappel","Précision","TFP"])
    corpus=col2.multiselect("Corpus",["Interne","Externe"],default=["Interne","Externe"])
    if corpus:
        data=results[results["Corpus"].isin(corpus)].copy()
        data["Valeur"]=data[metric]/100
        chart=alt.Chart(data).mark_bar(cornerRadiusTopLeft=3,cornerRadiusTopRight=3).encode(
            x=alt.X("Modèle:N",sort=list(NAMES),title=None,axis=alt.Axis(labelAngle=-20,labelLimit=175)),
            xOffset=alt.XOffset("Corpus:N",sort=["Interne","Externe"]),
            y=alt.Y("Valeur:Q",scale=alt.Scale(domain=[0,1]),axis=alt.Axis(format="%",title=metric)),
            color=alt.Color("Corpus:N",scale=alt.Scale(domain=["Interne","Externe"],range=[LIME,GRAY]),title=None),
            tooltip=["Modèle","Corpus",alt.Tooltip("Valeur:Q",format=".2%")]
        ).properties(height=345)
        st.altair_chart(chart_style(chart),width="stretch")
        st.caption("Pour le TFP (taux de faux positifs), une valeur plus basse est préférable.")
    else:
        st.info("Sélectionnez au moins un corpus.")
    st.markdown("#### Comparaison détaillée")
    lot=st.radio("Corpus du tableau",["Interne","Externe"],horizontal=True)
    subset=results[results.Corpus==lot]
    cols=["Modèle","Exactitude","BA","Précision","Rappel","F1","TFP","Écart-type F1 (pts)","Écart-type BA (pts)"]
    formats={c:st.column_config.NumberColumn(format="%.2f %%") for c in cols[1:7]}
    formats.update({c:st.column_config.NumberColumn(format="%.2f") for c in cols[7:]})
    st.dataframe(subset[cols],hide_index=True,width="stretch",column_config=formats)
    st.download_button("Télécharger les résultats (CSV)",results.to_csv(index=False).encode("utf-8-sig"),
                       "resultats_six_variantes.csv","text/csv")
    st.markdown("#### Effet de l'attention")
    pairs=[]
    for f,i in [("MLP",0),("RNN",2),("HMM",4)]:
        for corpus_name in ["Interne","Externe"]:
            d=results[results.Corpus==corpus_name].set_index("Modèle")
            delta=d.loc[NAMES[i+1],metric]-d.loc[NAMES[i],metric]
            pairs.append({"Famille":f,"Corpus":corpus_name,"Variation (pts)":delta})
    delta_metric=pd.DataFrame(pairs)
    st.dataframe(delta_metric,hide_index=True,width="stretch",column_config={
        "Variation (pts)":st.column_config.NumberColumn(format="%+.2f")})
    st.caption(f"Variation de {metric} = avec attention − sans attention, en points. Calculée sur les moyennes affichées arrondies.")
    st.markdown("#### Matrices de confusion")
    m1,m2=st.columns(2)
    mlot=m1.radio("Jeu évalué",["Interne","Externe"],horizontal=True,key="matrix_lot")
    family=m2.selectbox("Famille",["MLP","RNN","HMM"])
    i={"MLP":0,"RNN":2,"HMM":4}[family]
    mx=st.columns(2)
    for k in range(2):
        row=results[(results.Corpus==mlot)&(results.Modèle==NAMES[i+k])].iloc[0]
        with mx[k]:
            st.markdown(f"**{NAMES[i+k]}**")
            st.altair_chart(confusion_chart(row),width="stretch")
            st.caption(f"BA : {row.BA:.2f} % · rappel : {row.Rappel:.2f} %")
    st.caption("VN : vrais négatifs · VP : vrais positifs · FP : faux positifs · FN : faux négatifs. Comptes moyens sur trois graines, donc parfois décimaux.")
    st.info("Source : TP_Phish_or_Legit.ipynb, section 12, comparaison alignée des six variantes. Le benchmark externe est petit (40 cas) et multicanal : les écarts sont descriptifs.")

with tabs[2]:
    st.subheader("Pourquoi l'exactitude équilibrée ?")
    st.write("Changez les valeurs de la matrice pour observer la différence entre l’Accuracy et la BA.")
    st.latex(r"Accuracy=\frac{VP+VN}{VP+VN+FP+FN}")
    st.latex(r"BA=\frac{1}{2}\left(\frac{VP}{VP+FN}+\frac{VN}{VN+FP}\right)")
    preset=st.radio("Exemple",["90 légitimes + 10 fraudes (tout légitime)","Benchmark équilibré (20 + 20)","Personnalisé"],horizontal=True)
    defaults={"90 légitimes + 10 fraudes (tout légitime)":(90,0,10,0),
              "Benchmark équilibré (20 + 20)":(19,1,16,4),"Personnalisé":(90,0,10,0)}[preset]
    a,b,c,d=st.columns(4)
    tn=a.number_input("VN",min_value=0,max_value=100000,value=defaults[0],step=1,key="vn_"+preset)
    fp=b.number_input("FP",min_value=0,max_value=100000,value=defaults[1],step=1,key="fp_"+preset)
    fn=c.number_input("FN",min_value=0,max_value=100000,value=defaults[2],step=1,key="fn_"+preset)
    tp=d.number_input("VP",min_value=0,max_value=100000,value=defaults[3],step=1,key="vp_"+preset)
    metrics=metrics_from_confusion(tn,fp,fn,tp)
    a,b,c,d=st.columns(4)
    a.metric("Accuracy",pct(metrics["Accuracy"]))
    b.metric("BA",pct(metrics["BA"]))
    c.metric("Rappel",pct(metrics["Rappel"]))
    d.metric("Spécificité",pct(metrics["Spécificité"]))
    total=tn+fp+fn+tp
    if total and tn+fp==tp+fn:
        st.success("Les classes ont le même effectif : Accuracy = BA.")
    elif metrics["BA"] is None:
        st.warning("La BA n’est pas définie pour cet exemple si une classe est absente.")
    else:
        st.caption(f"Effectifs : {tn+fp} légitimes et {tp+fn} fraudes. La BA accorde 50 % de poids à chaque classe.")
    st.markdown("**À retenir :** l’Accuracy mesure la réussite globale ; la BA mesure la réussite moyenne par classe.")

st.divider()
st.caption("Phish or Legit ? — Wijdane AARROUB · ENSET Mohammedia · Master SDIA")
