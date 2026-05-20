import pandas as pd
import matplotlib.pyplot as plt

def plot_feature_importance(model, feature_names):

    importance = model.feature_importances_

    feature_importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importance
    })

    feature_importance_df = feature_importance_df.sort_values(
        by='Importance',
        ascending=False
    )

    print("\nFeature Importance:\n")

    print(feature_importance_df)

    # Plot
    plt.figure(figsize=(8, 5))

    plt.bar(
        feature_importance_df['Feature'],
        feature_importance_df['Importance']
    )

    plt.xlabel("Features")
    plt.ylabel("Importance")
    plt.title("Random Forest Feature Importance")

    plt.xticks(rotation=45)

    plt.tight_layout()

    plt.show()