from pyspark.sql import SparkSession
from pyspark.sql.functions import col, avg, count, when, desc
import os

class SparkEngine:
    def __init__(self, dataset_path='mental_health_dataset.csv'):
        self.dataset_path = dataset_path
        self.spark = None
        self.df = None
    
    def initialize_spark(self):
        """Initialize Spark session"""
        try:
            self.spark = SparkSession.builder \
                .appName("MentalHealthDigitalTwin") \
                .config("spark.driver.memory", "2g") \
                .config("spark.executor.memory", "2g") \
                .config("spark.sql.shuffle.partitions", "4") \
                .getOrCreate()
            
            self.spark.sparkContext.setLogLevel("ERROR")
            print("Spark session initialized successfully")
            return True
        except Exception as e:
            print(f"Spark initialization error: {e}")
            return False
    
    def load_data(self):
        """Load dataset into Spark DataFrame"""
        try:
            if not os.path.exists(self.dataset_path):
                print(f"Dataset not found: {self.dataset_path}")
                return False
            
            self.df = self.spark.read.csv(
                self.dataset_path,
                header=True,
                inferSchema=True
            )
            print(f"Data loaded: {self.df.count()} records")
            return True
        except Exception as e:
            print(f"Data loading error: {e}")
            return False
    
    def get_basic_stats(self):
        """Get basic statistics of the dataset"""
        if self.df is None:
            return None
        
        try:
            stats = self.df.describe().toPandas()
            return stats.to_dict()
        except Exception as e:
            print(f"Statistics error: {e}")
            return None
    
    def get_risk_distribution(self):
        """Analyze risk distribution across the dataset"""
        if self.df is None:
            return None
        
        try:
            distributions = {}
            
            risk_columns = ['Depression_Risk', 'Anxiety_Risk', 'Panic_Risk']
            
            for col_name in risk_columns:
                if col_name in self.df.columns:
                    dist = self.df.groupBy(col_name).count().toPandas()
                    distributions[col_name] = dist.to_dict('records')
            
            return distributions
        except Exception as e:
            print(f"Distribution analysis error: {e}")
            return None
    
    def analyze_by_demographics(self):
        """Analyze mental health metrics by demographic factors"""
        if self.df is None:
            return None
        
        try:
            results = {}
            
            # By Gender
            if 'Gender' in self.df.columns:
                gender_analysis = self.df.groupBy('Gender').agg(
                    avg('Stress_Level').alias('Avg_Stress'),
                    count('*').alias('Count')
                ).toPandas()
                results['by_gender'] = gender_analysis.to_dict('records')
            
            # By Age Group
            if 'Age' in self.df.columns:
                age_analysis = self.df.withColumn(
                    'Age_Group',
                    when(col('Age') < 25, 'Under 25')
                    .when(col('Age') < 35, '25-34')
                    .when(col('Age') < 45, '35-44')
                    .when(col('Age') < 55, '45-54')
                    .otherwise('55+')
                ).groupBy('Age_Group').agg(
                    avg('Stress_Level').alias('Avg_Stress'),
                    count('*').alias('Count')
                ).toPandas()
                results['by_age'] = age_analysis.to_dict('records')
            
            return results
        except Exception as e:
            print(f"Demographic analysis error: {e}")
            return None
    
    def get_correlation_insights(self):
        """Get insights about correlations in the data"""
        if self.df is None:
            return None
        
        try:
            numeric_cols = ['Sleep_Hours', 'Screen_Time', 'Stress_Level', 
                          'Physical_Activity', 'Social_Interaction']
            
            available_cols = [c for c in numeric_cols if c in self.df.columns]
            
            insights = {}
            for col_name in available_cols:
                stats = self.df.select(col_name).describe().toPandas()
                insights[col_name] = {
                    'mean': float(stats[stats['summary'] == 'mean'][col_name].values[0]),
                    'stddev': float(stats[stats['summary'] == 'stddev'][col_name].values[0]),
                    'min': float(stats[stats['summary'] == 'min'][col_name].values[0]),
                    'max': float(stats[stats['summary'] == 'max'][col_name].values[0])
                }
            
            return insights
        except Exception as e:
            print(f"Correlation insights error: {e}")
            return None
    
    def process_user_data(self, user_data):
        """Process individual user data through Spark"""
        try:
            user_df = self.spark.createDataFrame([user_data])
            
            # Calculate percentile ranks
            result = {
                'processed': True,
                'data': user_data
            }
            
            return result
        except Exception as e:
            print(f"User data processing error: {e}")
            return {'processed': False, 'error': str(e)}
    
    def run_full_analysis(self):
        """Run complete analysis pipeline"""
        results = {
            'basic_stats': self.get_basic_stats(),
            'risk_distribution': self.get_risk_distribution(),
            'demographics': self.analyze_by_demographics(),
            'correlations': self.get_correlation_insights()
        }
        return results
    
    def stop(self):
        """Stop Spark session"""
        if self.spark:
            self.spark.stop()
            print("Spark session stopped")


def run_spark_analysis():
    """Standalone function to run Spark analysis"""
    engine = SparkEngine()
    
    if not engine.initialize_spark():
        return None
    
    if not engine.load_data():
        engine.stop()
        return None
    
    results = engine.run_full_analysis()
    engine.stop()
    
    return results


if __name__ == '__main__':
    print("Running Spark Analysis...")
    results = run_spark_analysis()
    
    if results:
        print("\n=== Analysis Results ===")
        for key, value in results.items():
            print(f"\n{key}:")
            print(value)
    else:
        print("Analysis failed")
