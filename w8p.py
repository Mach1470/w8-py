import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import re
from collections import Counter

# ======================================================================
# Part 1: Data Loading and Exploration
# ======================================================================

def load_data(file_path):
    """
    Loads the CORD-19 metadata.csv file into a pandas DataFrame.
    If the file is not found, it creates a small sample DataFrame
    for demonstration purposes.
    """
    try:
        # Attempt to load the actual metadata file
        df = pd.read_csv(file_path)
        st.success(f"Successfully loaded '{file_path}'")
        return df
    except FileNotFoundError:
        st.warning(
            f"File not found: '{file_path}'. Using a sample dataset instead."
        )
        # Create a sample DataFrame if the file doesn't exist
        data = {
            'cord_uid': ['0', '1', '2', '3', '4', '5'],
            'title': [
                'First paper on COVID-19 and vaccines',
                'A study of SARS-CoV-2 transmission',
                'Public health response to the pandemic',
                'The economic impact of coronavirus',
                'Case report on viral pneumonia in 2020',
                'Recent advances in virology and immunology'
            ],
            'journal': [
                'Journal of Medicine',
                'Journal of Virology',
                'Public Health Today',
                'Economic Review',
                'Journal of Medicine',
                'Journal of Immunology'
            ],
            'abstract': [
                'A detailed analysis of vaccine trials and their efficacy.',
                'This research investigates the transmission dynamics of SARS-CoV-2.',
                'We examine various strategies implemented by governments.',
                'Analyzing the global economic fallout of the pandemic.',
                'A rare case of viral pneumonia was found in a patient in Wuhan.',
                'This paper highlights new research on virology.'
            ],
            'publish_time': [
                '2020-03-15',
                '2020-05-20',
                '2021-01-10',
                '2020-04-01',
                '2020-02-28',
                '2022-06-01'
            ],
            'authors': [
                'Smith, J.',
                'Jones, A. & Brown, B.',
                'Lee, C.',
                'Miller, S. et al.',
                'Garcia, L.',
                'Wilson, K.'
            ]
        }
        df_sample = pd.DataFrame(data)
        return df_sample

# Load the data for the application
df = load_data('metadata.csv')

# ======================================================================
# Part 2: Data Cleaning and Preparation
# ======================================================================

def clean_data(df):
    """
    Cleans and prepares the DataFrame for analysis.
    """
    # Make a copy to avoid SettingWithCopyWarning
    df_clean = df.copy()

    # Drop rows with missing publication dates as they are crucial for time-based analysis
    df_clean.dropna(subset=['publish_time'], inplace=True)
    
    # Drop rows with missing abstracts as they are useful for text analysis
    df_clean.dropna(subset=['abstract'], inplace=True)

    # Convert 'publish_time' to datetime format
    df_clean['publish_time'] = pd.to_datetime(df_clean['publish_time'], errors='coerce')
    
    # Drop rows where the date conversion failed
    df_clean.dropna(subset=['publish_time'], inplace=True)

    # Extract the year into a new column
    df_clean['publish_year'] = df_clean['publish_time'].dt.year

    # Extract source data
    df_clean['source'] = df_clean['journal'].str.split().str[0]

    # Calculate abstract word count
    df_clean['abstract_word_count'] = df_clean['abstract'].apply(lambda x: len(str(x).split()))

    # Clean and preprocess titles for word frequency analysis
    df_clean['cleaned_title'] = df_clean['title'].str.lower().str.replace('[^a-z\s]', '', regex=True)

    return df_clean

df_cleaned = clean_data(df)

# ======================================================================
# Part 3: Data Analysis and Visualization Functions
# ======================================================================

def plot_publications_over_time(df):
    """Plots the number of publications per year."""
    yearly_counts = df['publish_year'].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(10, 6))
    yearly_counts.plot(kind='bar', ax=ax, color='teal')
    ax.set_title('Publications by Year')
    ax.set_xlabel('Year')
    ax.set_ylabel('Number of Papers')
    plt.xticks(rotation=45)
    st.pyplot(fig)

def plot_top_journals(df, num_journals=10):
    """Plots a bar chart of the top N publishing journals."""
    top_journals = df['journal'].value_counts().head(num_journals)
    fig, ax = plt.subplots(figsize=(12, 8))
    top_journals.plot(kind='barh', ax=ax, color='salmon')
    ax.set_title(f'Top {num_journals} Publishing Journals')
    ax.set_xlabel('Number of Papers')
    ax.set_ylabel('Journal Name')
    ax.invert_yaxis()
    st.pyplot(fig)

def plot_top_words_in_titles(df, num_words=20):
    """Finds and plots the most frequent words in paper titles."""
    all_titles_text = ' '.join(df['cleaned_title'].dropna())
    words = re.findall(r'\b\w+\b', all_titles_text)
    
    # Define a simple list of stopwords to filter out
    stopwords = {'the', 'a', 'an', 'in', 'of', 'and', 'for', 'with', 'on', 'is', 'by', 'as', 'to'}
    
    # Filter out stopwords and short words
    filtered_words = [word for word in words if word not in stopwords and len(word) > 2]
    
    word_counts = Counter(filtered_words)
    top_words = word_counts.most_common(num_words)
    
    words, counts = zip(*top_words)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.bar(words, counts, color='purple')
    ax.set_title(f'Top {num_words} Most Frequent Words in Titles')
    ax.set_xlabel('Words')
    ax.set_ylabel('Frequency')
    plt.xticks(rotation=90)
    st.pyplot(fig)

# ======================================================================
# Part 4: Streamlit Application
# ======================================================================

def create_streamlit_app():
    """
    Builds and runs the Streamlit application.
    """
    st.set_page_config(layout="wide")
    st.title("CORD-19 Data Explorer")
    st.write("A simple exploration of research papers from the CORD-19 dataset.")
    
    # Check if the dataframe is empty
    if df_cleaned.empty:
        st.error("The dataset is empty after cleaning. Please check your data.")
        return

    # Interactive Widgets
    st.sidebar.header("Filter and View Options")
    
    # Year Slider
    min_year = int(df_cleaned['publish_year'].min())
    max_year = int(df_cleaned['publish_year'].max())
    year_range = st.sidebar.slider(
        "Select publication year range",
        min_value=min_year,
        max_value=max_year,
        value=(min_year, max_year)
    )

    # Filter data based on the selected year range
    filtered_df = df_cleaned[
        (df_cleaned['publish_year'] >= year_range[0]) & 
        (df_cleaned['publish_year'] <= year_range[1])
    ]

    # Display the visualizations
    st.header(f"Analysis for the years {year_range[0]} - {year_range[1]}")

    if filtered_df.empty:
        st.write("No data found for the selected year range. Please adjust the slider.")
    else:
        st.subheader("1. Publications Over Time")
        plot_publications_over_time(filtered_df)

        st.subheader("2. Top Publishing Journals")
        plot_top_journals(filtered_df)
        
        st.subheader("3. Top Words in Titles")
        plot_top_words_in_titles(filtered_df)
    
    # Show a sample of the data
    st.header("Sample Data")
    st.dataframe(filtered_df.head(10))

# Run the app
if __name__ == "__main__":
    create_streamlit_app()