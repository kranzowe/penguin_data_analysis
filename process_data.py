'''penguins! - Owen Kranz

Exploratory data analysis and neural network classification of penguin species
AI was used for visualization and neural network implementation'''


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.neural_network import MLPClassifier

def clean_data():
    # load, pandas cuz its good at this. mark what na values are labelled as
    df = pd.read_csv('data.csv', na_values=['NA'])
 
    print(f"shape {df.shape}")

    # needed a lil ai help to compute this
    print(f"\nMissing values:\n{df.isnull().sum()}")
    
    # clean column names
    df.columns = (df.columns
                  .str.replace(r'\s*\([^)]*\)', '', regex=True)
                  .str.strip()
                  .str.replace(' ', '_')
                  .str.lower())
    
    # simplify species names to just first word
    df['species'] = df['species'].str.split().str[0]
    
    # datetimes need converted
    df['date_egg'] = pd.to_datetime(df['date_egg'])
    
    # test like structure for bad values
    assert (df['body_mass'].dropna() > 0).all(), "bad body mass found"
    assert (df['culmen_length'].dropna() > 0).all(), "bad culmen length found"
    assert (df['flipper_length'].dropna() > 0).all(), "bad flipper length found"
    
    # creating a new flag for measurement missing since that is what we
    # care about
    df['has_measurements'] = df[['culmen_length', 'culmen_depth', 
                                   'flipper_length', 'body_mass']].notna().all(axis=1)
    df['has_sex'] = df['sex'].notna()
    
    # remove comments wont need em
    df = df.drop('comments', axis=1)
    
    print(f"num penguins: {len(df)}")
    print(f"complete measurements: {df['has_measurements'].sum()}")
    print(f"sex data: {df['has_sex'].sum()}")\
    

    
    # reate df for only birds w/ measurements
    df_complete = df[df['has_measurements']].copy()

    df_complete.to_csv('penguins_cleaned.csv', index=False)
    
    return df_complete

def exploratory_plots(df):
    """create exploratory plots analyzing measurements by species and sex"""
    ""

    # set style
    sns.set_style("whitegrid")
    plt.rcParams['figure.dpi'] = 100

    # nice colors for the diff species
    species_colors = {'Adelie': "#FC2D2D", 'Gentoo': "#504ECD", 'Chinstrap': "#45D182"}

    # boxplots of measurements by species
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    measurements = [('culmen_length', 'Bill Length (mm)'),
                   ('culmen_depth', 'Bill Depth (mm)'),
                   ('flipper_length', 'Flipper Length (mm)'),
                   ('body_mass', 'Body Mass (g)')]

    for ax, (col, title) in zip(axes, measurements):
        for species in df['species'].unique():
            data = df[df['species'] == species][col]
            ax.boxplot([data], positions=[list(df['species'].unique()).index(species)],
                      widths=0.6, patch_artist=True,
                      boxprops=dict(facecolor=species_colors.get(species, '#95A5A6')),
                      medianprops=dict(color='black', linewidth=2))
        ax.set_xticks(range(len(df['species'].unique())))
        ax.set_xticklabels([s.capitalize() for s in df['species'].unique()])
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig('measurements_by_species.png', bbox_inches='tight')
    plt.close()


    # scatter plot between meas
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # bill v flipper length
    for species in df['species'].unique():
        data = df[df['species'] == species]
        axes[0, 0].scatter(data['culmen_length'], data['flipper_length'],
                          c=species_colors.get(species), label=species.capitalize(),
                          alpha=0.6, s=50)
    axes[0, 0].set_xlabel('Bill Length (mm)')
    axes[0, 0].set_ylabel('Flipper Length (mm)')
    axes[0, 0].set_title('Bill Length vs Flipper Length')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    # bill  v body mass
    for species in df['species'].unique():
        data = df[df['species'] == species]
        axes[0, 1].scatter(data['culmen_length'], data['body_mass'],
                          c=species_colors.get(species), label=species.capitalize(),
                          alpha=0.6, s=50)
    axes[0, 1].set_xlabel('Bill Length (mm)')
    axes[0, 1].set_ylabel('Body Mass (g)')
    axes[0, 1].set_title('Bill Length vs Body Mass')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    # flipper lengh vs body mass
    for species in df['species'].unique():
        data = df[df['species'] == species]
        axes[1, 0].scatter(data['flipper_length'], data['body_mass'],
                          c=species_colors.get(species), label=species.capitalize(),
                          alpha=0.6, s=50)
    axes[1, 0].set_xlabel('Flipper Length (mm)')
    axes[1, 0].set_ylabel('Body Mass (g)')
    axes[1, 0].set_title('Flipper Length vs Body Mass')
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)

    # bill depth vs bill length
    for species in df['species'].unique():
        data = df[df['species'] == species]
        axes[1, 1].scatter(data['culmen_depth'], data['culmen_length'],
                          c=species_colors.get(species), label=species.capitalize(),
                          alpha=0.6, s=50)
    axes[1, 1].set_xlabel('Bill Depth (mm)')
    axes[1, 1].set_ylabel('Bill Length (mm)')
    axes[1, 1].set_title('Bill Depth vs Bill Length')
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('plot_measurement_relationships.png', bbox_inches='tight')
    plt.close()
    print("Created plot_measurement_relationships.png")

    # correlations plot, a matrix plot oooo ahhh
    numeric_cols = ['culmen_length', 'culmen_depth', 'flipper_length', 'body_mass']
    corr_matrix = df[numeric_cols].corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
                square=True, linewidths=1, cbar_kws={"shrink": 0.8},
                xticklabels=['Bill Length', 'Bill Depth', 'Flipper Length', 'Body Mass'],
                yticklabels=['Bill Length', 'Bill Depth', 'Flipper Length', 'Body Mass'])
    ax.set_title('Correlation Matrix for Penguin Measurements', fontsize=14, pad=20)
    plt.tight_layout()
    plt.savefig('plot_correlation_heatmap.png', bbox_inches='tight')
    plt.close()

def train_neural_network(df):

    # set what to train on 
    feature_cols = ['culmen_length', 'culmen_depth', 'flipper_length', 'body_mass']
    X = df[feature_cols].values
    y = df['species'].values

    # gotta convert the species names to vlaues so the nn can get a loss 
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    # need some of the data for training and some for testing. 70 30 split
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.3, random_state=42, stratify=y_encoded)

    # x data has to be normalize, sklearn actualy v easy i like this
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # gonna make the nn smol since I dont want overfitting and kinda want 
    # wrong classification to visualize it
    nn_classifier = MLPClassifier(
        hidden_layer_sizes=(4, 4),
        activation='relu',
        solver='adam',
        max_iter=400,
        random_state=42,
        learning_rate_init=0.001
    )

    nn_classifier.fit(X_train_scaled, y_train)

    # prediction
    y_train_pred = nn_classifier.predict(X_train_scaled)
    y_test_pred = nn_classifier.predict(X_test_scaled)
    # for debuggin
    train_accuracy = accuracy_score(y_train, y_train_pred)
    test_accuracy = accuracy_score(y_test, y_test_pred)
    # whoa automated reports are cool
    print(classification_report(y_test, y_test_pred,
                                target_names=label_encoder.classes_))

    # send data to plot func
    analyze_classification(y_test, y_test_pred,
                            label_encoder,
                            X_test_scaled)

    return

def analyze_classification(y_test, y_test_pred,
                             label_encoder,
                             X_test_scaled):
    
    # need a table to analyze how well it classifies each species
    # confusion matrix shows actual vs predicted for each species
    cm = confusion_matrix(y_test, y_test_pred)
    
    # normalize to percentages (normalize by row - actual species)
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    
    # create a heatmap of the confusion matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_percent, annot=True, fmt='.1f', cmap='Blues', 
                xticklabels=label_encoder.classes_,
                yticklabels=label_encoder.classes_,
                cbar_kws={"shrink": 0.8, "label": "Percentage (%)"})
    plt.title('Confusion Matrix - Species Classification (%)', fontsize=14, pad=20)
    plt.xlabel('Predicted Species')
    plt.ylabel('Actual Species')
    plt.tight_layout()
    plt.savefig('plot_confusion_matrix.png', bbox_inches='tight')
    plt.close()
    print("Created plot_confusion_matrix.png")

    # need a scatter plot just like a scatter plot in 
    # exploratory plots that show misclassifications
    
    # get misclassified indices
    misclassified = y_test != y_test_pred
    
    # use same colors as exploratory plots
    species_colors = {'Adelie': "#FC2D2D", 'Gentoo': "#504ECD", 'Chinstrap': "#45D182"}
    
    # create scatter plot showing misclassifications
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # for each subplot, show correct vs misclassified
    plot_pairs = [
        (0, 2, 'Bill Length', 'Flipper Length'),  # culmen_length vs flipper_length
        (0, 3, 'Bill Length', 'Body Mass'),       # culmen_length vs body_mass
        (2, 3, 'Flipper Length', 'Body Mass'),    # flipper_length vs body_mass
        (1, 0, 'Bill Depth', 'Bill Length')       # culmen_depth vs culmen_length
    ]
    
    for ax, (feat1, feat2, label1, label2) in zip(axes.flat, plot_pairs):
        # plot correctly classified points
        for species_idx, species in enumerate(label_encoder.classes_):
            mask = (y_test == species_idx) & ~misclassified
            ax.scatter(X_test_scaled[mask, feat1], X_test_scaled[mask, feat2],
                      c=species_colors.get(species, '#95A5A6'), 
                      label=f'{species} (correct)',
                      alpha=0.6, s=50)
        
        # plot misclassified points with special markers showing actual -> predicted
        misclass_indices = np.where(misclassified)[0]
        # flag to add legend label only once
        added_misclass_label = False
        for idx in misclass_indices:
            actual_species = label_encoder.classes_[y_test[idx]]
            predicted_species = label_encoder.classes_[y_test_pred[idx]]
            
            # plot point with actual species color but with a circle outline
            ax.scatter(X_test_scaled[idx, feat1], X_test_scaled[idx, feat2],
                      c=species_colors.get(actual_species),
                      marker='o', s=200, linewidths=3,
                      edgecolors='red', alpha=0.7, zorder=5,
                      label='Misclassified (Actual→Predicted)' if not added_misclass_label else '')
            added_misclass_label = True
            
            # add text annotation showing actual -> predicted
            ax.annotate(f'{actual_species[:3]}→{predicted_species[:3]}',
                       xy=(X_test_scaled[idx, feat1], X_test_scaled[idx, feat2]),
                       xytext=(5, 5), textcoords='offset points',
                       fontsize=8, color='red', weight='bold',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                                edgecolor='red', alpha=0.8))
        
        ax.set_xlabel(f'{label1} (scaled)')
        ax.set_ylabel(f'{label2} (scaled)')
        ax.set_title(f'{label1} vs {label2}')
        ax.legend(loc='best')
        ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('plot_misclassifications.png', bbox_inches='tight')
    plt.close()
    print("Created plot_misclassifications.png")
    print(f"\nTotal misclassifications: {misclassified.sum()} out of {len(y_test)}")

if __name__ == "__main__":
    df_complete = clean_data()
    exploratory_plots(df_complete)
    train_neural_network(df_complete)