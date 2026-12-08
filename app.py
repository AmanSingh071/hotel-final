import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

BASE = Path(__file__).parent
MODEL_PATH = BASE / 'best_cancellation_model.joblib'
METRICS_PATH = BASE / 'model_metrics.json'
SCHEMA_PATH = BASE / 'input_schema.json'
DASH_PATH = BASE / 'dashboard_sample.csv'


st.set_page_config(page_title='StayWise | Hotel Cancellation Intelligence', page_icon='🏨', layout='wide')

# Theme switch: users can change the app appearance from the sidebar.
dark_mode = st.sidebar.toggle("Dark mode", value=True)
if dark_mode:
    page_bg, panel_bg = "#111827", "#1f2937"
    text_color, muted_color = "#f3f4f6", "#aab4c3"
    border_color, metric_bg, metric_text = "#374151", "#f4f7fb", "#172b4d"
    plotly_template = "plotly_dark"
else:
    page_bg, panel_bg = "#f7f9fc", "#ffffff"
    text_color, muted_color = "#172b4d", "#64748b"
    border_color, metric_bg, metric_text = "#dce3ec", "#ffffff", "#172b4d"
    plotly_template = "plotly_white"

px.defaults.template = plotly_template

css = '''
<style>
.stApp {{ background:PAGE_BG; color:TEXT_COLOR; }}
[data-testid="stHeader"] {{ background:transparent; }}
[data-testid="stSidebar"] {{ background:PANEL_BG; }}
[data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li, [data-testid="stMarkdownContainer"] label,
.stText, .stCaption {{ color:TEXT_COLOR; }}
[data-testid="stCaptionContainer"] p {{ color:MUTED_COLOR !important; }}
.block-container {{ padding-top:1.4rem; padding-bottom:2rem; }}
[data-testid="stMetric"] {{
    background:METRIC_BG !important; padding:14px 16px;
    border-radius:12px; border:1px solid BORDER_COLOR;
}}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p,
[data-testid="stMetricLabel"] div, [data-testid="stMetricValue"],
[data-testid="stMetricValue"] div, [data-testid="stMetricDelta"],
[data-testid="stMetricDelta"] div {{
    color:METRIC_TEXT !important; opacity:1 !important;
}}
[data-testid="stMetricValue"] {{ font-weight:650; }}
div[data-baseweb="input"] > div, div[data-baseweb="select"] > div,
[data-testid="stNumberInput"] input, [data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea {{
    background:PANEL_BG; color:TEXT_COLOR; border-color:BORDER_COLOR;
}}
.hero {{ padding:22px 24px; border-radius:16px; background:linear-gradient(110deg,#102a43,#176b87); color:white; margin-bottom:18px; }}
.hero h1 {{ color:white; margin:0; font-size:2rem; }}
.hero p {{ color:#e5f3f8; margin:6px 0 0; }}
</style>
'''
for token, value in {
    "PAGE_BG": page_bg, "PANEL_BG": panel_bg, "TEXT_COLOR": text_color,
    "MUTED_COLOR": muted_color, "BORDER_COLOR": border_color,
    "METRIC_BG": metric_bg, "METRIC_TEXT": metric_text
}.items():
    css = css.replace(token, value)
css = css.replace("{{", "{").replace("}}", "}")
st.markdown(css, unsafe_allow_html=True)

@st.cache_resource
def load_assets():
    return joblib.load(MODEL_PATH), json.loads(METRICS_PATH.read_text()), json.loads(SCHEMA_PATH.read_text())

@st.cache_data
def load_dashboard():
    return pd.read_csv(DASH_PATH)

model, report, schema = load_assets()
df = load_dashboard()
metrics = report['metrics']

st.markdown('''<div class="hero"><h1>🏨 StayWise</h1><p>Hotel Booking Cancellation Intelligence · Monitor risk, predict cancellations, and take action earlier.</p></div>''', unsafe_allow_html=True)

page = st.sidebar.radio('Navigate', ['Overview Dashboard', 'Cancellation Prediction', 'Manager Recommendations'])
st.sidebar.markdown('---')
st.sidebar.caption('Selected model')
st.sidebar.write('**' + report['selected_model'] + '**')
st.sidebar.caption('Model selection criterion: highest ROC-AUC on the held-out real test set.')

if page == 'Overview Dashboard':
    st.subheader('Booking performance overview')
    total=len(df); cancelled=int(df.is_cancelled.sum()); rate=100*cancelled/max(total,1)
    c1,c2,c3,c4=st.columns(4)
    c1.metric('Bookings in dashboard sample',f'{total:,}')
    c2.metric('Cancelled bookings',f'{cancelled:,}')
    c3.metric('Cancellation rate',f'{rate:.1f}%')
    c4.metric('Selected model ROC-AUC',f"{metrics['roc_auc']:.3f}")
    left,right=st.columns(2)
    with left:
        if 'hotel' in df:
            byhotel=df.groupby('hotel',as_index=False).agg(bookings=('is_cancelled','size'),cancellation_rate=('is_cancelled','mean'))
            byhotel['cancellation_rate']=byhotel.cancellation_rate*100
            fig=px.bar(byhotel,x='hotel',y='cancellation_rate',color='hotel',text_auto='.1f',title='Cancellation rate by hotel',labels={'cancellation_rate':'Cancellation rate (%)','hotel':'Hotel'})
            st.plotly_chart(fig,use_container_width=True)
    with right:
        if 'arrival_date_month' in df:
            months=['January','February','March','April','May','June','July','August','September','October','November','December']
            m=df.groupby('arrival_date_month',as_index=False).agg(cancellation_rate=('is_cancelled','mean'),bookings=('is_cancelled','size'))
            m['month_order']=m.arrival_date_month.map({x:i for i,x in enumerate(months)})
            m=m.sort_values('month_order')
            fig=px.line(m,x='arrival_date_month',y=m.cancellation_rate*100,markers=True,title='Cancellation rate by arrival month',labels={'arrival_date_month':'Arrival month','y':'Cancellation rate (%)'})
            st.plotly_chart(fig,use_container_width=True)
    left,right=st.columns(2)
    with left:
        if 'market_segment' in df:
            seg=df.groupby('market_segment',as_index=False).agg(cancellation_rate=('is_cancelled','mean'),bookings=('is_cancelled','size'))
            seg['cancellation_rate']*=100
            st.plotly_chart(px.bar(seg,x='market_segment',y='cancellation_rate',title='Cancellation rate by market segment',labels={'cancellation_rate':'Cancellation rate (%)'}),use_container_width=True)
    with right:
        if 'lead_time' in df:
            st.plotly_chart(px.histogram(df,x='lead_time',color=df.is_cancelled.map({0:'Not cancelled',1:'Cancelled'}),nbins=35,barmode='overlay',opacity=.75,title='Booking lead time distribution',labels={'lead_time':'Lead time (days)','color':'Outcome'}),use_container_width=True)
    st.caption('Dashboard charts use a representative sample of the original hotel-booking records included with this app.')

elif page == 'Cancellation Prediction':
    st.subheader('Predict cancellation risk for a booking')
    st.write('Enter booking details below. The model excludes final reservation-status fields to prevent target leakage.')
    with st.form('booking_form'):
        vals={}
        # Organize features in compact logical groups
        groups={
            'Stay & arrival':['hotel','arrival_date_year','arrival_date_month','arrival_date_week_number','arrival_date_day_of_month','stays_in_weekend_nights','stays_in_week_nights','lead_time'],
            'Guest profile & history':['adults','children','babies','is_repeated_guest','previous_cancellations','previous_bookings_not_canceled'],
            'Booking channel & room':['meal','market_segment','distribution_channel','reserved_room_type','assigned_room_type','deposit_type','customer_type','booking_changes'],
            'Price & requests':['adr','days_in_waiting_list','required_car_parking_spaces','total_of_special_requests','country']
        }
        for group, fields in groups.items():
            available=[f for f in fields if f in schema]
            if available:
                st.markdown('**'+group+'**')
                cols=st.columns(2)
                for i,f in enumerate(available):
                    spec=schema[f]
                    with cols[i%2]:
                        if spec['type']=='categorical':
                            opts=spec['options']; default=spec['default']
                            idx=opts.index(default) if default in opts else 0
                            vals[f]=st.selectbox(f.replace('_',' ').title(),opts,index=idx)
                        else:
                            lo=float(spec['min']); hi=float(spec['max']); default=float(spec['default'])
                            if hi<=lo: hi=lo+1
                            step=float(spec.get('step',1))
                            if step<=0: step=1
                            vals[f]=st.number_input(f.replace('_',' ').title(),min_value=float(lo),max_value=float(hi),value=float(np.clip(default,lo,hi)),step=step)
        submitted=st.form_submit_button('Predict cancellation risk',type='primary',use_container_width=True)
    if submitted:
        row={c:vals.get(c, schema[c]['default']) for c in report['features']}
        X=pd.DataFrame([row],columns=report['features'])
        # preserve numerical dtypes expected by the pipeline
        for c,spec in schema.items():
            if c in X and spec['type']=='numeric': X[c]=pd.to_numeric(X[c],errors='coerce')
            elif c in X: X[c]=X[c].astype(str)
        probability=float(model.predict_proba(X)[0,1]); prediction=int(probability>=0.5)
        st.markdown('---')
        a,b,c=st.columns(3)
        a.metric('Prediction','Likely to cancel' if prediction else 'Likely to complete')
        b.metric('Estimated cancellation probability',f'{probability:.1%}')
        c.metric('Risk category','High' if probability>=.70 else 'Medium' if probability>=.35 else 'Low')
        st.progress(min(max(probability,0),1))
        if probability>=.70:
            st.error('High cancellation risk. Consider proactive confirmation and a policy-compliant deposit or guarantee.')
        elif probability>=.35:
            st.warning('Moderate cancellation risk. Send a reminder and reconfirm arrival plans closer to check-in.')
        else:
            st.success('Low cancellation risk. Continue standard guest communication and service preparation.')
        st.caption('This is a statistical estimate, not a guarantee. Use it as decision support, not as an automatic booking rejection.')

elif page == 'Manager Recommendations':
    st.subheader('Business recommendations for reservation teams')
    st.write('Use predicted risk to prioritize service actions while protecting guest experience.')
    st.markdown('''
**1. High-risk bookings**
- Prioritize personal confirmation for bookings with elevated predicted cancellation probability.
- For flexible or refundable bookings, communicate cancellation deadlines clearly.
- Apply deposits or guarantees only where permitted by the hotel’s published policy and local law.

**2. Medium-risk bookings**
- Send a confirmation reminder and verify arrival time, room requirements, and contact details.
- Offer easy modification options to convert uncertain stays into date changes rather than cancellations.

**3. Low-risk bookings**
- Maintain standard communication and focus on upselling relevant services without unnecessary friction.

**4. Portfolio-level actions**
- Monitor cancellation rates by hotel, month, market segment, deposit type, and lead-time band.
- Review overbooking and staffing decisions using aggregate forecasts, not a single booking prediction.
- Track precision, recall, ROC-AUC, and calibration monthly; retrain when booking patterns materially change.
- Audit outcomes across customer segments to identify unfair or unintended impacts.
''')
    st.info('Operational guardrail: never deny a reservation solely because of this model score. Keep a human review step and provide consistent booking terms.')

st.markdown('---')
st.caption(f"Model: {report['selected_model']} · Held-out real test set · Accuracy {metrics['accuracy']:.3f} · Precision {metrics['precision']:.3f} · Recall {metrics['recall']:.3f} · F1 {metrics['f1']:.3f} · ROC-AUC {metrics['roc_auc']:.3f}")
st.caption('Faker-generated guest names, emails, phone numbers, and profile attributes are not used as predictive features.')
