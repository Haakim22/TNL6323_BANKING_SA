import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import os

# --- PATH RESOLUTION ---
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, '..'))

data_path = os.path.join(project_root, 'data', 'processed', 'pre_processed_dataset.csv')
logo_path = os.path.join(script_dir, 'assets', 'AuthentiSenti.png')

# 1. Configure Page Layout & Theme Aesthetics
st.set_page_config(
    page_title="AuthentiSenti Dashboard", 
    page_icon="🏦", 
    layout="wide",
    initial_sidebar_state="collapsed"
)

# 2. Header Section with Logo Integration (Native Streamlit + CSS Tuning)
st.markdown(
    """
    <style>
        [data-testid="stHorizontalBlock"] div:first-child img {
            border-radius: 50% !important;
            object-fit: cover !important;
            aspect-ratio: 1 / 1 !important;
        }
        .tight-text {
            margin-top: -25px !important;
            color: #888888;
            font-size: 1.1rem;
        }
    </style>
    """,
    unsafe_allow_html=True
)

# Allocate columns: smaller ratio for logo (0.4) pulls the title closer horizontally
col_logo, col_title = st.columns([0.4, 4])

with col_logo:
    try:
        st.image(logo_path, width=120)
    except Exception:
        st.title("🏦")

with col_title:
    st.title("AuthentiSenti Architecture")
    st.markdown(
        "<p class='tight-text'>"
        "Strategic Competitor Intelligence & Aspect-Based Sentiment Analysis for Malaysian Digital Banking"
        "</p>", 
        unsafe_allow_html=True
    )

# ==========================================
# PRODUCTION DATA PIPELINE & ASPECT INFERENCE
# ==========================================
@st.cache_data
def load_and_prepare_data():
    # Use dynamic path instead of hardcoded string
    df = pd.read_csv(data_path)
    
    # Standardize Bank Names
    df['Bank'] = df['App'].replace({
        'MAE': 'MAE',
        'CIMB_OCTO': 'CIMB OCTO',
        'TnG_eWallet': 'TnG eWallet'
    })
    
    df['Review'] = df['Review_Text']
    df['Sentiment'] = df['Final_Label']

    # Get rating stars if the column exists, else default to 'N/A'
    if 'Rating' in df.columns:
        df['Stars'] = df['Rating'].apply(lambda x: '⭐' * int(x) if pd.notnull(x) else 'N/A')
    else:
        df['Stars'] = 'N/A' 
    
    # Create the "Aspect" column dynamically via key financial authentication mappings
    def extract_aspect(text):
        if not isinstance(text, str):
            return "None"
        text_lower = text.lower()
        
        if any(k in text_lower for k in ['otp', 'tac', 'sms']):
            return "OTP / TAC"
        elif any(k in text_lower for k in ['login', 'log in', 'masuk', 'username']):
            return "Log In"
        elif any(k in text_lower for k in ['password', 'pin', 'kata laluan']):
            return "Password/PIN"
        elif any(k in text_lower for k in ['biometric', 'fingerprint', 'face id', 'faceid', 'scan', 'cap jari']):
            return "Biometric Authentication"
        elif 'secure2u' in text_lower:
            return "Secure2u"
        elif 'update' in text_lower:
            return "App Update Friction"
        else:
            return "None"
            
    df['Aspect'] = df['Review_Text'].apply(extract_aspect)
    return df[['Bank', 'Stars', 'Review', 'Sentiment', 'Aspect']]

# Ingest full scale production logs
try:
    raw_df = load_and_prepare_data()
except FileNotFoundError:
    st.error(f"Failed to locate the processed dataset at: {data_path}. Please run the preprocessing pipeline first.")
    st.stop()

# 3. Navigation Tabs
st.markdown(
    """
    <style>
        .stTabs [data-baseweb="tab-list"] {
            gap: 24px !important; 
        }
    </style>
    """,
    unsafe_allow_html=True
)

# Create distinct tabs for dashboard sections
tab_mae, tab_global, tab_tester, tab_audit = st.tabs([
    "🟡 MAE Focus Insights", 
    "📊 Cross-Bank Analytics", 
    "🔍 Live Tester",
    "⚖️ Audit & Calibration"
])

# ==========================================
# TAB 1: MAE FOCUS INSIGHTS
# ==========================================
with tab_mae:
    df_mae = raw_df[raw_df["Bank"] == "MAE"]

    # ==========================================
    # KPI METRIC CARDS
    # ==========================================
    #     
    # Calculate High-Level Metrics for MAE
    mae_total = len(df_mae)
    mae_neg = len(df_mae[df_mae["Sentiment"] == "Negative"])
    mae_pos = len(df_mae[df_mae["Sentiment"] == "Positive"])
    mae_neg_ratio = (mae_neg / mae_total * 100) if mae_total > 0 else 0

    # Calculate main pain point for MAE
    df_neg_active = df_mae[(df_mae["Sentiment"] == "Negative") & (df_mae["Aspect"] != "None")]
    if not df_neg_active.empty:
        top_pain_point = df_neg_active["Aspect"].mode()[0]
    else:
        top_pain_point = "Stable / None"
    
    # Render Executive KPI Metric Cards
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("2026 Total Reviews", mae_total)
    m2.metric("Negative Feedback", mae_neg, delta=f"{mae_neg_ratio:.1f}%", delta_color="inverse")
    m3.metric("Positive Feedback", mae_pos)
    m4.metric("Primary Issue", top_pain_point)
    
    st.divider()
    
    # ==========================================
    # DATA VISUALIZATION GRID
    # ==========================================
    mae_c1, mae_c2 = st.columns(2)
    
    with mae_c1:
        st.markdown("#### 📈 MAE Sentiment Distribution")
        fig_mae_pie = px.pie(
            df_mae, 
            names='Sentiment', 
            color='Sentiment', 
            hole=0.4, 
            color_discrete_map={"Negative": "#EF553B", "Positive": "#00CC96", "Neutral": "#636EFA"}
        )
        
        # Apply bold formatting and black color to the text inside the pie chart
        fig_mae_pie.update_traces(
            texttemplate='<b>%{percent}</b>', 
            textfont_color='black',
            textfont_size=14 # Optional: slightly enlarge the text for better readability
        )
        
        fig_mae_pie.update_layout(margin=dict(t=20, b=20, l=20, r=20), showlegend=True)
        st.plotly_chart(fig_mae_pie, use_container_width=True)
        
    with mae_c2:
        st.markdown("#### 🚨 MAE Main Issues")
        df_mae_neg = df_mae[df_mae["Sentiment"] == "Negative"]
        if not df_mae_neg.empty and not (df_mae_neg["Aspect"] == "None").all():
            mae_aspect_counts = df_mae_neg[df_mae_neg["Aspect"] != "None"]["Aspect"].value_counts().reset_index()
            mae_aspect_counts.columns = ['Pain Point', 'Friction Count']
            mae_aspect_counts = mae_aspect_counts.sort_values(by='Friction Count', ascending=True)
            
            fig_mae_bar = px.bar(
                mae_aspect_counts, 
                x='Friction Count', 
                y='Pain Point', 
                orientation='h', 
                color='Friction Count',
                color_continuous_scale=px.colors.sequential.Reds
            )
            fig_mae_bar.update_layout(margin=dict(t=20, b=20, l=20, r=20), coloraxis_showscale=False)
            st.plotly_chart(fig_mae_bar, use_container_width=True)
        else:
            st.info("No localized authentication failure aspects identified for MAE.")
            
    st.divider()

    # ==========================================
    # STRATEGIC RECOMMENDATION ENGINE
    # ==========================================
    st.markdown("#### 💡 Strategic Recommendation")
    
    # Define rule-based strategic recommendations tailored to Malaysian Fintech -> rule-based approach because of 
        # Recommender systems predict user preferences but the system is designed to provide technical solution (No preference from users)
        # Data Scarcity (Cold Start) problem
    recommendation_map = {
        "OTP / TAC": {
            "title": "Optimize SMS Gateway & Telco Routing",
            "action": "Investigate latency spikes with local tier-1 SMS aggregators (e.g., Maxis, CelcomDigi routes). Consider prompting high-frequency transactors to switch fully to integrated push authenticators to bypass telco network delays."
        },
        "Log In": {
            "title": "Audit Server Gateway Concurrent Session Limits",
            "action": "The high volume of login complaints indicates API gateway timeouts or session synchronization friction. Review OAuth token expiration rates and optimize database indexing on user credentials."
        },
        "Password/PIN": {
            "title": "Refactor Pin Entry Fallback UX",
            "action": "Users are encountering validation loops. Implement a more forgiving fallback framework, clarify error messages for locked accounts, and verify localized keyboard rendering bugs on Android devices."
        },
        "Biometric Authentication": {
            "title": "Update Android/iOS Biometric SDK Mappings",
            "action": "Ensure the latest native fingerprint/FaceID integration API layers are backward compatible. Fix the bug where a failed biometric scan freezes the app instead of instantly reverting to a PIN prompt."
        },
        "Secure2u": {
            "title": "Audit Secure2u Push Notification Handshake",
            "action": "Ensure background daemon permissions are clearly explained to the user. Investigate if push tokens are failing to register properly following device migration or security patch rollouts."
        },
        "App Update Friction": {
            "title": "Optimize Post-Deployment Cache Clearing",
            "action": "A spike here suggests local database schemas are corrupting upon update. Introduce an automated cache-clearing sequence on the initial launch of a new version build."
        },
        "Stable / None": {
            "title": "Maintain Baseline Performance",
            "action": "Authentication layers are running within optimal parameters. Continue routine regression monitoring and focus engineering efforts on non-auth feature sets."
        }
    }

    # Determine priority based on your existing negative feedback ratio
    if mae_neg_ratio > 35:
        severity_color = "🔴 CRITICAL PRIORITY"
        ui_box = st.error
    elif mae_neg_ratio > 15:
        severity_color = "🟡 MEDIUM PRIORITY"
        ui_box = st.warning
    else:
        severity_color = "🟢 LOW PRIORITY"
        ui_box = st.success

    # Fetch the corresponding recommendation
    rec = recommendation_map.get(top_pain_point, recommendation_map["Stable / None"])

    # Render Recommendation Card
    with st.container():
        ui_box(f"**{severity_color}: Action Plan Required for '{top_pain_point}'**")
        st.markdown(f"""
        > **Proposed Fix:** {rec['title']}
        >
        > **Interpretation:** {rec['action']}
        """)
    
    st.divider()

    # ==========================================
    # INTERACTIVE REVIEW TABLE
    # ==========================================

    st.markdown("#### 📋 Filterable User Reviews")
    
    # 1. Setup Filter UI
    filter_c1, filter_c2 = st.columns(2)
    
    with filter_c1:
        sentiment_options = ["All"] + list(df_mae["Sentiment"].dropna().unique())
        selected_sentiment = st.selectbox("Filter by Sentiment:", sentiment_options)
        
    with filter_c2:
        aspect_options = ["All"] + list(df_mae["Aspect"].dropna().unique())
        selected_aspect = st.selectbox("Filter by Aspect:", aspect_options)
        
    # 2. Apply Filters to a copy of the dataframe
    filtered_df = df_mae.copy()
    
    if selected_sentiment != "All":
        filtered_df = filtered_df[filtered_df["Sentiment"] == selected_sentiment]
        
    if selected_aspect != "All":
        filtered_df = filtered_df[filtered_df["Aspect"] == selected_aspect]
        
    # 3. Clean up the dataframe for display
    # Drop the redundant 'Bank' column and ensure preferred column order
    display_df = filtered_df.drop(columns=["Bank"])
    
    # 4. Render the Table
    st.dataframe(
        display_df.style.set_properties(**{'background-color': '#1E1E1E', 'color': 'white'}),
        use_container_width=True,
        hide_index=True # Hides the arbitrary 0, 1, 2, 3 row numbers for a cleaner look
    )

# ==========================================
# --- TAB 2: CROSS-BANK ANALYTICS ---
# ==========================================
with tab_global:
    # Sidebar-style control box using an isolated container
    with st.container():
        selected_bank = st.selectbox(
            "Selected Bank:", 
            ["All Banks", "MAE (Maybank)", "CIMB OCTO", "Touch 'n Go eWallet"]
        )
    
    st.write("") # Spacer
    
    # Filter dataset based on drop-down selection
    mapping = {
        "All Banks": "All",
        "MAE (Maybank)": "MAE",
        "CIMB OCTO": "CIMB OCTO",
        "Touch 'n Go eWallet": "TnG eWallet"
    }
    filter_val = mapping[selected_bank]
    df = raw_df if filter_val == "All" else raw_df[raw_df["Bank"] == filter_val]

    # ==========================================
    # KPI METRIC CARDS
    # ==========================================
    
    # Calculate High-Level Metrics for KPI Cards
    total_reviews = len(df)
    neg_count = len(df[df["Sentiment"] == "Negative"])
    pos_count = len(df[df["Sentiment"] == "Positive"])
    neg_ratio = (neg_count / total_reviews * 100) if total_reviews > 0 else 0
    
    # Calculate main pain point for the filtered global dataset
    df_neg_active = df[(df["Sentiment"] == "Negative") & (df["Aspect"] != "None")]
    if not df_neg_active.empty:
        top_pain_point = df_neg_active["Aspect"].mode()[0]
    else:
        top_pain_point = "Stable / None"
    
    # Render Executive KPI Metric Cards
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Reviews Indexed", total_reviews)
    m2.metric("Negative Sentiment", neg_count, delta=f"{neg_ratio:.1f}% of Total", delta_color="inverse")
    m3.metric("Positive Sentiment", pos_count)
    m4.metric("Primary Issue", top_pain_point)
    
    st.write("") # Spacer
    st.divider()
    
    # ==========================================
    # DATA VISUALIZATION GRID
    # ==========================================

    # Data Visualization Grid Block
    chart_col1, chart_col2 = st.columns(2)
    
    with chart_col1:
        st.markdown("#### 📈 Global Sentiment Distribution")
        fig_pie = px.pie(
            df, 
            names='Sentiment', 
            color='Sentiment', 
            hole=0.4, 
            color_discrete_map={"Negative": "#EF553B", "Positive": "#00CC96", "Neutral": "#636EFA"}
        )
        
        # Apply bold formatting and black color to the text inside the pie chart
        fig_pie.update_traces(
            texttemplate='<b>%{percent}</b>', 
            textfont_color='black',
            textfont_size=14 # Optional: slightly enlarge the text for better readability
        )
        
        fig_pie.update_layout(margin=dict(t=20, b=20, l=20, r=20), showlegend=True)
        st.plotly_chart(fig_pie, use_container_width=True)
        
    with chart_col2:
        st.markdown("#### 🚨 Top Authentication Friction Points")
        df_neg = df[df["Sentiment"] == "Negative"]
        if not df_neg.empty and not (df_neg["Aspect"] == "None").all():
            aspect_counts = df_neg[df_neg["Aspect"] != "None"]["Aspect"].value_counts().reset_index()
            aspect_counts.columns = ['Pain Point', 'Friction Count']
            aspect_counts = aspect_counts.sort_values(by='Friction Count', ascending=True)
            
            fig_bar = px.bar(
                aspect_counts, 
                x='Friction Count', 
                y='Pain Point', 
                orientation='h', 
                color='Friction Count',
                color_continuous_scale=px.colors.sequential.Reds
            )
            fig_bar.update_layout(margin=dict(t=20, b=20, l=20, r=20), coloraxis_showscale=False)
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.info("No localized authentication failure aspects identified for the current selection query.")
            
    st.divider()
    
    # ==========================================
    # HEAD-TO-HEAD COMPARISON MODULE
    # ==========================================

    st.markdown("#### ⚔️ Head-to-Head Platform Comparison")
    
    # 1. UI for selecting the two banks to compare
    comp_col1, comp_col2 = st.columns(2)
    bank_list = [b for b in raw_df["Bank"].dropna().unique() if b != "All"]
    
    with comp_col1:
        # Default to the first bank in the list
        bank_a = st.selectbox("Select Bank A:", bank_list, index=0, key="comp_a")
    with comp_col2:
        # Default to the second bank in the list
        bank_b = st.selectbox("Select Bank B:", bank_list, index=1 if len(bank_list) > 1 else 0, key="comp_b")

    # 2. Render comparison only if different banks are selected
    if bank_a != bank_b:
        # Isolate data for just the two selected banks from the raw dataframe
        df_comp = raw_df[raw_df["Bank"].isin([bank_a, bank_b])]
        
        comp_chart1, comp_chart2 = st.columns(2)
        
        with comp_chart1:
            # Calculate percentages so the comparison is fair regardless of review volume
            sentiment_pct = df_comp.groupby(['Bank', 'Sentiment']).size().reset_index(name='Count')
            sentiment_pct['Percentage'] = sentiment_pct.groupby('Bank')['Count'].transform(lambda x: x / x.sum() * 100)
            
            fig_comp_sent = px.bar(
                sentiment_pct, 
                x='Sentiment', 
                y='Percentage', 
                color='Bank', 
                barmode='group',
                text_auto='.1f',
                color_discrete_sequence=['#636EFA', '#FFA15A'], # Distinct colors for contrast
                title=f"Sentiment Distribution: {bank_a} vs {bank_b} (%)"
            )
            # Format the text on the bars
            fig_comp_sent.update_traces(texttemplate='%{y:.1f}%', textposition='outside', textfont_color='white')
            fig_comp_sent.update_layout(margin=dict(t=40, b=20, l=20, r=20), yaxis_title="% of Total Reviews")
            st.plotly_chart(fig_comp_sent, use_container_width=True)
            
        with comp_chart2:
            # Filter for negative reviews with actual aspects to compare pain points
            df_comp_neg = df_comp[(df_comp["Sentiment"] == "Negative") & (df_comp["Aspect"] != "None")]
            
            if not df_comp_neg.empty:
                aspect_comp = df_comp_neg.groupby(['Aspect', 'Bank']).size().reset_index(name='Friction Count')
                
                fig_comp_aspect = px.bar(
                    aspect_comp,
                    x='Friction Count',
                    y='Aspect',
                    color='Bank',
                    barmode='group',
                    orientation='h',
                    color_discrete_sequence=['#636EFA', '#FFA15A'],
                    title="Authentication Pain Point Volumes"
                )
                fig_comp_aspect.update_layout(margin=dict(t=40, b=20, l=20, r=20), xaxis_title="Total Complaints")
                st.plotly_chart(fig_comp_aspect, use_container_width=True)
            else:
                st.info(f"No specific authentication failures logged for {bank_a} vs {bank_b}.")
    else:
        st.warning("Please select two distinct platforms to enable the head-to-head visualization.")

    st.divider()

    # ==========================================
    # INTERACTIVE REVIEW TABLE
    # ==========================================

    st.markdown("#### 📋 Actionable Granular Logs")
    
    # 1. Setup Filter UI for the table
    # Using unique keys for these selectboxes to prevent conflicts with other tabs
    filter_c1, filter_c2, filter_c3 = st.columns(3)
    
    with filter_c1:
        bank_options = ["All"] + list(df["Bank"].dropna().unique())
        table_bank = st.selectbox("Filter by Bank:", bank_options, key="global_filter_bank")
        
    with filter_c2:
        sentiment_options = ["All"] + list(df["Sentiment"].dropna().unique())
        table_sentiment = st.selectbox("Filter by Sentiment:", sentiment_options, key="global_filter_sentiment")
        
    with filter_c3:
        aspect_options = ["All"] + list(df["Aspect"].dropna().unique())
        table_aspect = st.selectbox("Filter by Aspect:", aspect_options, key="global_filter_aspect")
        
    # 2. Apply Filters to a copy of the dataframe
    filtered_df = df.copy()
    
    if table_bank != "All":
        filtered_df = filtered_df[filtered_df["Bank"] == table_bank]
        
    if table_sentiment != "All":
        filtered_df = filtered_df[filtered_df["Sentiment"] == table_sentiment]
        
    if table_aspect != "All":
        filtered_df = filtered_df[filtered_df["Aspect"] == table_aspect]
        
    # 3. Render the Table
    # The 'Bank' and 'Stars' columns are retained automatically from the data loader step
    st.dataframe(
        filtered_df.style.set_properties(**{'background-color': '#1E1E1E', 'color': 'white'}),
        use_container_width=True,
        hide_index=True # Hides the arbitrary row numbers for a cleaner layout
    )

# ==========================================
# TAB 3: THE LIVE TESTER
# ==========================================
with tab_tester:
    st.subheader("Real-Time Sentiment & Aspect Extraction")
    st.markdown("Submit your review for real-time model analysis")
    
    user_input = st.text_area(
        "Input Review Text:", 
        placeholder="e.g., The application keeps giving a timeout error every single time the TAC SMS tries to load.",
        height=120
    )
    
    if st.button("Extract", type="primary"):
        if user_input.strip() == "":
            st.warning("Execution halted: Please input a non-empty text string.")
        else:
            with st.spinner("Model processing..."):
                try:
                    response = requests.post("http://localhost:8000/analyze", json={"text": user_input})
                    if response.status_code == 200:
                        result = response.json()
                        st.markdown("### 📊 Classification Summary")
                        
                        res_c1, res_c2 = st.columns(2)
                        
                        with res_c1:
                            sentiment = result['sentiment']
                            confidence = result['confidence']
                            
                            # Define sentiment-to-emoji mapping
                            sentiment_emojis = {
                                "Positive": "🙂",
                                "Negative": "🙁",
                                "Neutral": "😐"
                            }
                            # Fallback emoji if sentiment is an unexpected string
                            status_emoji = sentiment_emojis.get(sentiment, "")
                            
                            # Inject the emoji directly into the display text string
                            if sentiment == "Negative":
                                st.error(f"Predicted Sentiment: **{sentiment} {status_emoji}**")
                            elif sentiment == "Positive":
                                st.success(f"Predicted Sentiment: **{sentiment} {status_emoji}**")
                            else:
                                st.info(f"Predicted Sentiment: **{sentiment} {status_emoji}**")
                                
                            st.progress(confidence / 100.0)
                            st.caption(f"Inference Certainty Index: {confidence}%")
                            
                        with res_c2:
                            # Create two inner columns inside the right container
                            sub_col_aspect, sub_col_emoji = st.columns(2)
                            
                            with sub_col_aspect:
                                st.markdown("**Extracted Aspects:**")
                                extracted_aspects = result.get('extracted_aspects', [])
                                
                                # Map color to the predicted sentiment
                                if sentiment == "Positive":
                                    color_tag = ":green"
                                elif sentiment == "Negative":
                                    color_tag = ":red"
                                else:
                                    color_tag = ":blue" # Fallback for neutral
                                
                                if extracted_aspects:
                                    for aspect in extracted_aspects:
                                        # Apply the dynamic color tag directly to the aspect string
                                        st.markdown(f"• {color_tag}[**{aspect}**]")
                                else:
                                    st.write("*No domain-specific authentication aspects isolated in sequence context.*")
                            
                            with sub_col_emoji:
                                # Isolate emoji detection variables
                                emojis_found = result.get('emojis_detected', [])
                                emoji_sent = result.get('emoji_sentiment', 'None')
                                
                                # Set up matching color tag for the emoji text based on sentiment
                                if emoji_sent == "Positive":
                                    emoji_color = ":green"
                                elif emoji_sent == "Negative":
                                    emoji_color = ":red"
                                else:
                                    emoji_color = ":blue"

                                if emojis_found:
                                    st.markdown("**Detected Emojis:**")
                                    for emoji in emojis_found:
                                        st.markdown(f"• {emoji_color}[**{emoji}**]")
                                else:
                                    st.markdown("**Detected Emojis:**")
                                    st.write("*None*")

                    else:
                        st.error("Error communicating with backend model endpoints.")
                except requests.exceptions.ConnectionError:
                    st.error("Connection Refused: Verify your background FastAPI server terminal is active.")

# ==========================================
# TAB 4: AUDIT & CALIBRATION (QA/Technical Tab)
# ==========================================
with tab_audit:
    st.subheader("⚙️ Model Performance & Data Quality Audit")
    
    source_df = pd.read_csv(data_path)
    source_df['Bank'] = source_df['App'].replace({
        'MAE': 'MAE', 
        'CIMB_OCTO': 'CIMB OCTO', 
        'TnG_eWallet': 'TnG eWallet'
    })
    source_df['Sentiment'] = source_df['Final_Label']

    # ==========================================
    # SENTIMENT VS STAR RATING
    # ==========================================

    st.markdown("#### 📊 Sentiment vs. Star Rating Alignment")

    if 'Rating' in source_df.columns:
        # Performance summary metrics
        avg_stars = source_df.groupby('Sentiment')['Rating'].mean().round(2)

        # Key Metrics Display
        s1, s2, s3 = st.columns(3)
        s1.metric("Positive Reviews: Average Stars ⭐", avg_stars.get('Positive', 'N/A'))
        s2.metric("Neutral Reviews: Average Stars ⭐",  avg_stars.get('Neutral', 'N/A'))
        s3.metric("Negative Reviews: Average Stars ⭐", avg_stars.get('Negative', 'N/A'))
    
        # Prepare chart data
        star_sent = source_df.groupby(['Rating', 'Sentiment']).size().reset_index(name='Count')

        # Visualization
        fig_stars = px.bar(
            star_sent,
            x='Rating',
            y='Count',
            color='Sentiment',
            barmode='group',
            color_discrete_map={"Negative": "#EF553B", "Positive": "#00CC96", "Neutral": "#636EFA"},
            labels={'Rating': 'User Star Rating (1-5)', 'Count': 'Number of Reviews'},
            title="Do star ratings align with predicted sentiment?"
        )
        fig_stars.update_xaxes(tickvals=[1, 2, 3, 4, 5])
        fig_stars.update_layout(margin=dict(t=40, b=20, l=20, r=20))
        st.plotly_chart(fig_stars, use_container_width=True, key="audit_stars_chart")
    else:
        st.info("No star rating column found in dataset.")

    st.divider()

    # ==========================================
    # AUTOMATED MISMATCH UX LOG DETECTOR
    # ==========================================
    st.markdown("#### 🔍 Mismatch Detector")
    st.markdown("Identify Reviews with Mismatched Ratings and Feedback.")
    
    if 'Rating' in source_df.columns:
        # Define logic boundaries
        # Condition 1: Low Stars (<=2) but classified as Positive (False Positive candidate)
        # Condition 2: High Stars (>=4) but classified as Negative (False Negative candidate)
        cond_false_pos = (source_df['Rating'] <= 2) & (source_df['Sentiment'] == 'Positive')
        cond_false_neg = (source_df['Rating'] >= 4) & (source_df['Sentiment'] == 'Negative')
        
        # Flag anomalies
        source_df['Mismatch'] = cond_false_pos | cond_false_neg
        
        def assign_reason(row):
            if row['Rating'] <= 2 and row['Sentiment'] == 'Positive':
                return "False Positive Loop (Low Star / Positive Sentiment Match)"
            elif row['Rating'] >= 4 and row['Sentiment'] == 'Negative':
                return "False Negative Loop (High Star / Negative Sentiment Match)"
            return "Aligned"
            
        source_df['Mismatch Reason'] = source_df.apply(assign_reason, axis=1)
        
        # Isolate anomalies to build standard clean QA Log
        mismatch_df = source_df[source_df['Mismatch'] == True].copy()
        
        if not mismatch_df.empty:
            display_mismatch = mismatch_df[['Review_Text', 'Rating', 'Sentiment']]
            display_mismatch.columns = ['User Review Text', 'User Star Rating', 'Model Predicted Sentiment']
                        
            st.dataframe(
                display_mismatch.style.set_properties(**{'background-color': '#2A1F1F', 'color': '#FFD2D2', 'border-color': '#EF553B'}),
                use_container_width=True,
                hide_index=True
            )
        else:
            st.success("🎉 **Calibration Complete:** Zero explicit directional variance anomalies isolated in data repository pipelines.")
    else:
        st.info("Cannot execute mismatch detection without a valid ground truth 'Rating' column.")