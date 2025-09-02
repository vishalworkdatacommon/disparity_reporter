import pandas as pd
import lightgbm as lgb
from sklearn.ensemble import IsolationForest
import os
import argparse
from tqdm import tqdm

class DisparityReporter:
    def __init__(self, data_path, model_path):
        self.data = self.load_data(data_path)
        self.model = self.load_model(model_path)

    def load_data(self, path):
        """Loads the processed SAHIE dataset from the local artifacts directory."""
        script_dir = os.path.dirname(os.path.abspath(__file__))
        full_data_path = os.path.join(script_dir, 'required_artifacts', path)
        if not os.path.exists(full_data_path):
            raise FileNotFoundError(f"Artifact not found: {full_data_path}. Please run Project 1 and copy the output to the 'required_artifacts' directory.")
        print("Loading dataset...")
        return pd.read_csv(full_data_path)

    def load_model(self, path):
        """Loads the trained LightGBM model from the local artifacts directory."""
        script_dir = os.path.dirname(os.path.abspath(__file__))
        full_model_path = os.path.join(script_dir, 'required_artifacts', path)
        if not os.path.exists(full_model_path):
            raise FileNotFoundError(f"Artifact not found: {full_model_path}. Please run Project 1 and copy the output to the 'required_artifacts' directory.")
        print("Loading predictive model...")
        return lgb.Booster(model_file=full_model_path)

    def analyze_disparities(self, state_name, year, n_anomalies=10):
        """
        Analyzes disparities for a given state and year using Isolation Forest.
        """
        print(f"\nAnalyzing disparities for {state_name} in {year}...")
        state_data = self.data[(self.data['state_name'] == state_name) & (self.data['year'] == year)].copy()
        
        if state_data.empty:
            print(f"No data available for {state_name} in {year}.")
            return None

        # Predict uninsured rates for the state data
        features = ['year', 'statefips', 'countyfips', 'agecat', 'racecat', 'sexcat', 'iprcat']
        print("Generating model predictions...")
        state_data['predicted_pctui'] = self.model.predict(state_data[features])
        
        # Calculate the disparity (difference between actual and predicted)
        state_data['disparity'] = state_data['PCTUI'] - state_data['predicted_pctui']
        
        # Use Isolation Forest to find anomalies in the disparity
        print("Running Isolation Forest to detect anomalies...")
        iso_forest = IsolationForest(contamination='auto', random_state=42)
        
        # We fit on the 'disparity' column. Reshape is needed as it's a single feature.
        disparity_values = state_data[['disparity']].values
        state_data['anomaly_score'] = iso_forest.fit_predict(disparity_values)
        
        # Anomalies are marked as -1. We are interested in the ones with the highest positive disparity.
        anomalies = state_data[state_data['anomaly_score'] == -1].sort_values(by='disparity', ascending=False)
        
        print(f"Found {len(anomalies)} potential anomalies.")
        return anomalies.head(n_anomalies)

    def generate_report(self, state_name, year):
        """Generates a text report of the disparity analysis."""
        anomaly_df = self.analyze_disparities(state_name, year)
        
        if anomaly_df is None or anomaly_df.empty:
            return f"Could not generate a report for {state_name} in {year} due to lack of data or anomalies."

        report = f"""
        ==================================================
        Automated Health Insurance Disparity Report
        ==================================================
        State: {state_name}
        Year:  {year}

        Methodology:
        This report uses an Isolation Forest anomaly detection model to identify demographic
        groups with a significantly higher uninsured rate than predicted by a baseline machine
        learning model. A high positive 'disparity score' indicates a potential hotspot where
        uninsurance rates are unexpectedly high.

        Top {len(anomaly_df)} Disparity Hotspots Identified:
        --------------------------------------------------
        "
        
        for i, row in anomaly_df.iterrows():
            report += f"""

        {i+1}. County: {row['county_name']}
           - Demographics: {row['agecat_label']}, {row['racecat_label']}, {row['sexcat_label']}
           - Income Level: {row['iprcat_label']}
           - Actual Uninsured Rate:   {row['PCTUI']:.2f}%
           - Predicted Uninsured Rate: {row['predicted_pctui']:.2f}%
           - Disparity Score:         {row['disparity']:.2f}
        """
        
        report += """
        Conclusion:
        The groups listed above represent the most significant disparity hotspots identified
        by the analysis. These are areas where uninsurance rates are much higher than expected
        and may warrant further investigation or targeted policy interventions.
        ==================================================
        """
        
        return report

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Generate a health insurance disparity report.")
    parser.add_argument("--state", type=str, default="Texas", help="The state to analyze.")
    parser.add_argument("--year", type=int, default=2022, help="The year to analyze.")
    args = parser.parse_args()

    reporter = DisparityReporter(data_path='sahie_processed.csv', model_path='lgbm_model.txt')
    
    report_text = reporter.generate_report(args.state, args.year)
    
    print(report_text)
    
    # Save the report to a file
    output_filename = f'disparity_report_{args.state.replace(" ", "_")}_{args.year}.txt'
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(script_dir, output_filename)
    
    with open(output_path, 'w') as f:
        f.write(report_text)
    
    print(f"\nReport saved to {output_path}")