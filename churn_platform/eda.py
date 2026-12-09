"""Optional exploratory charts and separate customer clustering."""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

def perform_eda(df):
    print("\n\n-*-*-* EDA: Data Overview -*-*-*-\n")
    print("Shape:", df.shape)
    print("\nData Types:\n", df.dtypes)
    print("\nMissing Values:\n", df.isnull().sum())
    print("\nTarget Distribution:\n", df['Churn'].value_counts(normalize=True))

    df['TotalCharges_log'] = np.log1p(df['TotalCharges'])
    df['HistoricalRevenue'] = df['MonthlyCharges'] * df['tenure']

    # Violin Plots
    plt.figure(figsize=(12, 4))
    for i, col in enumerate(['tenure', 'MonthlyCharges', 'TotalCharges'], 1):
        plt.subplot(1, 3, i)
        sns.violinplot(data=df, x='Churn', y=col)
        plt.title(f'Violin Plot - {col} by Churn')
    plt.tight_layout()
    plt.show()

    # Correlation Matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(df[['tenure', 'MonthlyCharges', 'TotalCharges', 'HistoricalRevenue']].corr(), annot=True, cmap='coolwarm')
    plt.title('Correlation Matrix')
    plt.show()

    # Dynamic Bubble Dashboard
    fig = px.scatter(
        df,
        x='tenure',
        y='MonthlyCharges',
        color='Churn',
        size='HistoricalRevenue',
        hover_data=['Contract', 'PaymentMethod', 'InternetService'],
        title='Churn Pattern by Tenure & Monthly Charges (Bubble Size = HistoricalRevenue)',
        color_discrete_map={0: 'blue', 1: 'red'}
    )
    fig.show()

    plt.figure(figsize=(12, 4))
    for i, col in enumerate(['tenure', 'MonthlyCharges', 'TotalCharges_log'], 1):
        plt.subplot(1, 3, i)
        sns.kdeplot(data=df, x=col, hue='Churn', fill=True)
        plt.title(f"{col} Distribution by Churn")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(12, 4))
    for i, col in enumerate(['tenure', 'MonthlyCharges', 'TotalCharges'], 1):
        plt.subplot(1, 3, i)
        sns.boxplot(data=df, x='Churn', y=col)
        plt.title(f"{col} vs Churn")
    plt.tight_layout()
    plt.show()

    print("\n\n-*-*-*  HistoricalRevenue Analysis *-*-*-\n")
    clv_mean = df.groupby('Churn')['HistoricalRevenue'].mean()
    gain = ((clv_mean[0] - clv_mean[1]) / clv_mean[1]) * 100
    print(f"Churn=0 HistoricalRevenue: ${clv_mean[0]:,.2f}, Churn=1 HistoricalRevenue: ${clv_mean[1]:,.2f}")
    print(f"\n Non-churned customers are worth ~{gain:.1f}% more than churned ones.\n")

    plt.figure(figsize=(8, 4))
    sns.boxplot(data=df, x='Churn', y='HistoricalRevenue')
    plt.title('HistoricalRevenue Distribution by Churn')
    plt.show()

def cluster_customers(df):
    X_cluster = df[['tenure', 'MonthlyCharges', 'TotalCharges', 'HistoricalRevenue']]
    X_scaled = StandardScaler().fit_transform(X_cluster)
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    kmeans = KMeans(n_clusters=4, random_state=42)
    df['Cluster'] = kmeans.fit_predict(X_scaled)

    plt.figure(figsize=(8, 5))
    sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=df['Cluster'], palette='tab10')
    plt.title("Customer Segments via K-Means (PCA-reduced)")
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.tight_layout()
    plt.show()

    print("\nCluster Summary:\n")
    print(df.groupby('Cluster')[['Churn', 'HistoricalRevenue', 'MonthlyCharges', 'tenure']].mean())
    return df

