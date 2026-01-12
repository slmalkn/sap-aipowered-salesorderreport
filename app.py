"""
AI-Powered SAP Sales Reporter
==============================

A Streamlit application that allows users to ask natural language questions
about SAP sales data and automatically retrieves and visualizes the results.

Author: Senior Python Developer & AI Engineer
Tech Stack: Streamlit, Pandas, Plotly, Google Gemini AI, SAP OData
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import requests
from requests.auth import HTTPBasicAuth
import google.generativeai as genai
from dotenv import load_dotenv
import os
from typing import Optional, Dict, Any
from datetime import datetime
import urllib3

# ============================================================================
# CONFIGURATION
# ============================================================================

# Load environment variables
load_dotenv()

# SAP Configuration
SAP_ODATA_URL = os.getenv("SAP_ODATA_URL", "")
SAP_USERNAME = os.getenv("SAP_USERNAME", "")
SAP_PASSWORD = os.getenv("SAP_PASSWORD", "")

# AI Configuration
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")

# Configure Gemini AI
if GOOGLE_API_KEY:
    genai.configure(api_key=GOOGLE_API_KEY)

# SAP OData Entity Schema (Context for AI)
ODATA_SCHEMA = """
SAP OData Entity: SalesOrder
Fields:
- SalesOrder (String, Key): Sales order number
- SoldToParty (String): Customer ID
- SoldToPartyName (String): Customer full name
- TotalNetAmount (Decimal): Total net amount
- TransactionCurrency (String): Currency code (e.g., USD, EUR)
- CreationDate (DateTime): Order creation date (Format: YYYY-MM-DD)
- LastChangeDate (DateTime): Last change date
- OverallStatus (String): Order status (e.g., 'A', 'B', 'C')
- SalesOrderType (String): Order type
- SalesOrganization (String): Sales organization
- DistributionChannel (String): Distribution channel

OData V2 Filter Syntax Rules:
- String comparison: SoldToParty eq '1001'
- String contains: substringof('value', FieldName)
- Date comparison: CreationDate ge datetime'2024-01-01T00:00:00'
- Date range: CreationDate ge datetime'2024-01-01T00:00:00' and CreationDate le datetime'2024-12-31T23:59:59'
- Logical operators: and, or, not
- Comparison operators: eq (equal), ne (not equal), gt (greater than), ge (greater or equal), lt (less than), le (less or equal)

Important: 
- For customer name searches, use: SoldToPartyName eq 'Full Customer Name'
- For date ranges, always use datetime'YYYY-MM-DDTHH:MM:SS' format
- Combine multiple conditions with 'and' or 'or'
"""

# System prompt for LLM
SYSTEM_PROMPT = f"""You are an expert SAP OData V2 filter converter.

Your task: Convert natural language questions into valid OData V2 $filter query strings.

Context - {ODATA_SCHEMA}

Rules:
1. ONLY return the $filter value (the filter expression), nothing else
2. No markdown formatting, no code blocks, no explanations
3. Use proper OData V2 syntax
4. For dates, use datetime'YYYY-MM-DDTHH:MM:SS' format
5. For text fields, use single quotes
6. Multiple conditions: use 'and' or 'or'

Examples:
User: "Show me sales orders for Customer 1001"
Response: SoldToParty eq '1001'

User: "Sales for customer Selim Alkan in January 2024"
Response: SoldToPartyName eq 'Selim Alkan' and CreationDate ge datetime'2024-01-01T00:00:00' and CreationDate le datetime'2024-01-31T23:59:59'

User: "Sales orders between January 2024 and March 2024"
Response: CreationDate ge datetime'2024-01-01T00:00:00' and CreationDate le datetime'2024-03-31T23:59:59'

User: "All sales in 2024"
Response: CreationDate ge datetime'2024-01-01T00:00:00' and CreationDate le datetime'2024-12-31T23:59:59'

Now convert the user's query.
"""

# ============================================================================
# CORE FUNCTIONS
# ============================================================================

def convert_text_to_odata_filter(user_query: str) -> tuple[str, str]:
    """
    Convert natural language query to OData $filter string using Gemini AI.
    
    Args:
        user_query: Natural language question from the user
        
    Returns:
        Tuple of (filter_string, error_message)
        If successful: (filter_string, "")
        If failed: ("", error_message)
    """
    try:
        if not GOOGLE_API_KEY:
            return "", "⚠️ Google API Key not configured. Please set GOOGLE_API_KEY in .env file"
        
        # Initialize the model
        model = genai.GenerativeModel('gemini-2.5-flash-lite')
        
        # Create the full prompt
        full_prompt = f"{SYSTEM_PROMPT}\n\nUser Query: {user_query}"
        
        # Generate the filter
        response = model.generate_content(full_prompt)
        
        # Extract the filter string (remove any extra whitespace or newlines)
        filter_string = response.text.strip()
        
        # Basic validation: ensure it's not empty and doesn't contain markdown
        if not filter_string:
            return "", "AI returned an empty filter"
        
        if "```" in filter_string or "#" in filter_string:
            # Try to extract just the filter part
            lines = filter_string.split("\n")
            for line in lines:
                if line.strip() and not line.startswith("#") and "```" not in line:
                    filter_string = line.strip()
                    break
        
        return filter_string, ""
        
    except Exception as e:
        return "", f"❌ AI Error: {str(e)}"


def fetch_sap_data(odata_filter: str = "") -> tuple[Optional[pd.DataFrame], str]:
    """
    Fetch data from SAP OData service.
    
    Args:
        odata_filter: OData $filter string (optional)
        
    Returns:
        Tuple of (DataFrame, error_message)
        If successful: (DataFrame, "")
        If failed: (None, error_message)
    """
    try:
        if not SAP_ODATA_URL:
            return None, "⚠️ SAP OData URL not configured. Please set SAP_ODATA_URL in .env file"
        
        # Construct the full URL with filter
        params = {
            "$format": "json",
            "$top": "1000"  # Limit results for performance
        }
        
        if odata_filter:
            params["$filter"] = odata_filter
            
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        
        # Make the request with Basic Auth
        response = requests.get(
            SAP_ODATA_URL,
            params=params,
            auth=HTTPBasicAuth(SAP_USERNAME, SAP_PASSWORD),
            headers={
                "Accept": "application/json"
            },
            timeout=30,
            verify=False
        )
        
        # Check for HTTP errors
        response.raise_for_status()
        
        # Parse JSON response
        data = response.json()
        
        # Extract results from OData response
        if "d" in data and "results" in data["d"]:
            results = data["d"]["results"]
        elif "value" in data:
            results = data["value"]
        else:
            return None, "⚠️ Unexpected OData response format"
        
        # Convert to DataFrame
        if not results:
            return pd.DataFrame(), "ℹ️ No data found matching your query"
        
        df = pd.DataFrame(results)
        
        # Convert date strings to datetime
        if "CreationDate" in df.columns:
            df["CreationDate"] = pd.to_datetime(df["CreationDate"], errors='coerce')
        if "LastChangeDate" in df.columns:
            df["LastChangeDate"] = pd.to_datetime(df["LastChangeDate"], errors='coerce')
        
        # Convert amount to numeric
        if "TotalNetAmount" in df.columns:
            df["TotalNetAmount"] = pd.to_numeric(df["TotalNetAmount"], errors='coerce')
        
        return df, ""
        
    except requests.exceptions.Timeout:
        return None, "❌ Request timeout. SAP system is not responding."
    except requests.exceptions.ConnectionError:
        return None, "❌ Connection error. Cannot reach SAP system."
    except requests.exceptions.HTTPError as e:
        if e.response.status_code == 401:
            return None, "❌ Authentication failed. Check SAP username and password."
        elif e.response.status_code == 404:
            return None, "❌ OData service not found. Check SAP_ODATA_URL."
        else:
            return None, f"❌ HTTP Error {e.response.status_code}: {str(e)}"
    except Exception as e:
        return None, f"❌ Error fetching data: {str(e)}"


def generate_charts(df: pd.DataFrame) -> list:
    """
    Generate dynamic charts based on DataFrame content.
    
    Args:
        df: DataFrame with sales order data
        
    Returns:
        List of Plotly figure objects
    """
    charts = []
    
    if df.empty:
        return charts
    
    try:
        # Chart 1: Time Series - Sales over time (if date data exists)
        if "CreationDate" in df.columns and "TotalNetAmount" in df.columns:
            # Group by date and sum amounts
            time_series = df.groupby(df["CreationDate"].dt.date)["TotalNetAmount"].sum().reset_index()
            time_series.columns = ["Date", "Total Sales"]
            
            fig_time = px.line(
                time_series,
                x="Date",
                y="Total Sales",
                title="📈 Sales Trend Over Time",
                labels={"Total Sales": "Amount", "Date": "Date"},
                markers=True
            )
            fig_time.update_traces(line_color='#00C853', line_width=3)
            fig_time.update_layout(
                hovermode='x unified',
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
            )
            charts.append(fig_time)
        
        # Chart 2: Bar Chart - Top customers by sales
        if "SoldToPartyName" in df.columns and "TotalNetAmount" in df.columns:
            # Group by customer and sum amounts
            customer_sales = df.groupby("SoldToPartyName")["TotalNetAmount"].sum().reset_index()
            customer_sales = customer_sales.sort_values("TotalNetAmount", ascending=False).head(10)
            customer_sales.columns = ["Customer", "Total Sales"]
            
            fig_bar = px.bar(
                customer_sales,
                x="Total Sales",
                y="Customer",
                orientation='h',
                title="🏆 Top 10 Customers by Sales",
                labels={"Total Sales": "Amount", "Customer": "Customer Name"}
            )
            fig_bar.update_traces(marker_color='#2196F3')
            fig_bar.update_layout(
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
            )
            charts.append(fig_bar)
        
        # Chart 3: Pie Chart - Sales by Currency (if multiple currencies)
        if "TransactionCurrency" in df.columns and "TotalNetAmount" in df.columns:
            currency_sales = df.groupby("TransactionCurrency")["TotalNetAmount"].sum().reset_index()
            
            if len(currency_sales) > 1:  # Only show if multiple currencies
                fig_pie = px.pie(
                    currency_sales,
                    values="TotalNetAmount",
                    names="TransactionCurrency",
                    title="💰 Sales Distribution by Currency"
                )
                fig_pie.update_layout(
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                )
                charts.append(fig_pie)
        
    except Exception as e:
        st.warning(f"⚠️ Could not generate some charts: {str(e)}")
    
    return charts


# ============================================================================
# STREAMLIT UI
# ============================================================================

def main():
    """Main Streamlit application."""
    
    # Page configuration
    st.set_page_config(
        page_title="AI-Powered SAP Sales Reporter",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Custom CSS for better styling
    st.markdown("""
        <style>
        .main-header {
            font-size: 3rem;
            font-weight: bold;
            text-align: center;
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            padding: 1rem 0;
        }
        .sub-header {
            text-align: center;
            color: #666;
            margin-bottom: 2rem;
        }
        .metric-container {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 1.5rem;
            border-radius: 10px;
            color: white;
            text-align: center;
        }
        .stButton>button {
            width: 100%;
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            color: white;
            font-weight: bold;
            border: none;
            padding: 0.75rem;
            border-radius: 8px;
            font-size: 1.1rem;
        }
        .stButton>button:hover {
            background: linear-gradient(90deg, #764ba2 0%, #667eea 100%);
            transform: scale(1.02);
        }
        </style>
    """, unsafe_allow_html=True)
    
    # Header
    st.markdown('<h1 class="main-header">📊 AI-Powered SAP Sales Reporter</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Ask questions in natural language and get instant insights from your SAP data</p>', unsafe_allow_html=True)
    
    # Sidebar - Configuration Status
    with st.sidebar:
        st.header("⚙️ Configuration Status")
        
        config_status = {
            "SAP OData URL": "✅" if SAP_ODATA_URL else "❌",
            "SAP Credentials": "✅" if (SAP_USERNAME and SAP_PASSWORD) else "❌",
            "Google API Key": "✅" if GOOGLE_API_KEY else "❌"
        }
        
        for item, status in config_status.items():
            st.text(f"{status} {item}")
        
        if not all(v == "✅" for v in config_status.values()):
            st.warning("⚠️ Please configure missing items in .env file")
        
        st.divider()
        
        st.header("💡 Example Queries")
        st.markdown("""
        - Show me sales orders for Customer 1001
        - Sales for customer Selim Alkan in January 2024
        - All sales orders between January 2024 and March 2024
        - Sales in 2024 with status A
        - Top sales orders with amount greater than 10000
        """)
        
        st.divider()
        st.caption("Powered by Google Gemini AI & SAP OData")
    
    # Main content area
    st.header("🤔 Ask Your Data")
    
    # User input
    user_query = st.text_area(
        "Enter your question in natural language:",
        placeholder="e.g., Show me sales orders for Customer 1001 in January 2024",
        height=100,
        label_visibility="collapsed"
    )
    
    # Run analysis button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        run_button = st.button("🚀 Run Analysis", use_container_width=True)
    
    # Process query when button is clicked
    if run_button and user_query:
        with st.spinner("🤖 Converting your question to OData query..."):
            # Step 1: Convert to OData filter
            odata_filter, error = convert_text_to_odata_filter(user_query)
            
            if error:
                st.error(error)
                st.stop()
            
            # Display the generated filter (for transparency)
            with st.expander("🔍 Generated OData Filter (Click to view)", expanded=False):
                st.code(odata_filter, language="text")
                st.caption("This is the automatically generated OData filter query")
        
        with st.spinner("📡 Fetching data from SAP..."):
            # Step 2: Fetch data from SAP
            df, error = fetch_sap_data(odata_filter)
            
            if error:
                st.warning(error)
                if df is None:
                    st.stop()
        
        # Step 3: Display results
        if df is not None and not df.empty:
            # KPIs
            st.header("📊 Key Metrics")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                total_orders = len(df)
                st.metric(
                    label="Total Orders",
                    value=f"{total_orders:,}",
                    delta=None
                )
            
            with col2:
                if "TotalNetAmount" in df.columns:
                    total_sales = df["TotalNetAmount"].sum()
                    st.metric(
                        label="Total Sales",
                        value=f"${total_sales:,.2f}",
                        delta=None
                    )
            
            with col3:
                if "TotalNetAmount" in df.columns:
                    avg_order = df["TotalNetAmount"].mean()
                    st.metric(
                        label="Avg Order Value",
                        value=f"${avg_order:,.2f}",
                        delta=None
                    )
            
            with col4:
                if "SoldToParty" in df.columns:
                    unique_customers = df["SoldToParty"].nunique()
                    st.metric(
                        label="Unique Customers",
                        value=f"{unique_customers:,}",
                        delta=None
                    )
            
            st.divider()
            
            # Data Table
            st.header("📋 Sales Order Data")
            
            # Select relevant columns for display
            display_columns = [col for col in [
                "SalesOrder", "SoldToPartyName", "TotalNetAmount", 
                "TransactionCurrency", "CreationDate", "OverallStatus"
            ] if col in df.columns]
            
            if display_columns:
                st.dataframe(
                    df[display_columns],
                    use_container_width=True,
                    height=400
                )
            else:
                st.dataframe(df, use_container_width=True, height=400)
            
            # Download button
            csv = df.to_csv(index=False)
            st.download_button(
                label="⬇️ Download Data as CSV",
                data=csv,
                file_name=f"sap_sales_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
            
            st.divider()
            
            # Charts
            st.header("📈 Visualizations")
            
            charts = generate_charts(df)
            
            if charts:
                # Display charts in columns
                if len(charts) == 1:
                    st.plotly_chart(charts[0], use_container_width=True)
                elif len(charts) == 2:
                    col1, col2 = st.columns(2)
                    with col1:
                        st.plotly_chart(charts[0], use_container_width=True)
                    with col2:
                        st.plotly_chart(charts[1], use_container_width=True)
                else:
                    for i, chart in enumerate(charts):
                        st.plotly_chart(chart, use_container_width=True)
            else:
                st.info("ℹ️ No charts available for this dataset")
        
        elif df is not None and df.empty:
            st.info("ℹ️ No results found matching your query. Try a different question.")
    
    elif run_button and not user_query:
        st.warning("⚠️ Please enter a question first")
    
    # Footer
    st.divider()
    st.caption("💡 Tip: Make sure your .env file is configured with valid SAP credentials and Google API key")


if __name__ == "__main__":
    main()
