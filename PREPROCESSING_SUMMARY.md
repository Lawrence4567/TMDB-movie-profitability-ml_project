# TMDB Movie Data Preprocessing - Revised Approach
## Response to Professor Feedback

---

## Summary of Changes

This revised preprocessing script addresses all key points from the professor's feedback:

### 1. ✅ Narrowing the Scope

**Professor's Feedback:** "The team may consider narrowing the scope of the project. Instead of running ML on the entire dataset, it may be more effective to filter a specific subset of data for ML tasks."

**Our Response:**
We implemented focused filtering criteria to create a high-quality, relevant subset:

```python
Filtering Criteria:
- Minimum vote count: ≥50 (ensures sufficient audience engagement)
- Minimum budget: ≥$100,000 (excludes ultra-low-budget films)
- Release year: 2000 onwards (modern film industry focus)
- Must have runtime data (quality check)
- Must have both budget AND revenue data (for profitability calculation)
```

**Impact:**
- Original dataset: ~10,000 movies
- Filtered dataset: ~3,000-4,000 high-quality movies
- More reliable ML models with better data quality
- Focus on modern film industry (2000-2023)

---

### 2. ✅ Handling Multi-Valued Columns

**Professor's Feedback:** "The TMDB dataset has two multi-valued columns (production companies & genres). I have uploaded a short script file and a data-preprocessing workbook for the project. The team may consider using the script file to handle these two columns."

**Our Response:**
We used the provided `convert_list_column_to_binary()` function from the professor's script:

```python
# For genres - convert all genres to binary features
data = convert_list_column_to_binary(data, 'genres')

# For production_companies - only keep companies appearing ≥100 times
data = convert_list_column_to_binary(data, 'production_companies', threshold=100)
```

**Result:**
- Genres: ~20 binary features (one per genre)
- Production Companies: ~40-50 binary features (major studios only)
- Ready for ML algorithms (no categorical encoding needed)

---

### 3. ✅ Removing Pre-Release Films

**Professor's Feedback:** "The team may also need to remove films with 'pre-release' status from the dataset."

**Our Response:**
```python
# Define cutoff date
cutoff_date = pd.to_datetime('2023-12-31')

# Remove pre-release films
data = data[data['release_date'] <= cutoff_date]

# Remove films with missing release dates
data = data[data['release_date'].notna()]
```

**Impact:**
- All future/unreleased films removed
- Only movies with actual performance data retained
- Ensures all metrics (revenue, ratings, votes) are final

---

### 4. ✅ Defining Popularity and Rating Metrics

**Professor's Feedback:** "The team may need to decide how to use vote_average, vote_count, and popularity to determine whether a film is popular or highly rated."

**Our Response:**
We created clear, separate metrics for popularity and rating:

#### Popularity Metrics:
```python
# Composite popularity score (normalized)
popularity_score = 0.6 × popularity_normalized + 0.4 × vote_count_normalized

# Categories
- Low, Medium, High, Very High (quartiles)
- is_popular (binary): top 25% = 1

# Engagement score
engagement_score = popularity_score × vote_average / 10
```

#### Rating Metrics:
```python
# Rating categories
- Poor: 0-5.5
- Average: 5.5-6.5
- Good: 6.5-7.5
- Excellent: 7.5-10

# Binary indicator
- is_highly_rated: vote_average ≥ 7.0
```

**Rationale:**
- **Popularity** = Audience reach (how many people engaged)
- **Rating** = Audience satisfaction (how much they liked it)
- **Engagement** = Combined metric (reach × satisfaction)

---

### 5. ✅ Using Datetime Extraction Function

**Professor's Feedback:** "For Q4, I included a short function in the script file to extract different date and time elements from the release date. The team may use this function here."

**Our Response:**
```python
# Used professor's extract_datetime_features() function
data = extract_datetime_features(data, 'release_date')
```

**Features Created:**
- Year, month, quarter, day
- Day of week, week of year
- Is weekend, is_month_start, is_month_end
- Decade
- Plus custom features: season, is_summer_release, is_holiday_release

**Use for Q4:** Analyzing how release timing affects popularity trends

---

### 6. ✅ Refining Research Questions

**Professor's Feedback:** "For Q1 & Q2, the two may result in somewhat the same ML tasks. The team may consider rephrasing them a bit differently."

**Original Questions:**
- Q1: What are the most influential features (e.g., budget, genre, rating) that determine a movie's profitability?
- Q2: Can we predict whether a movie will be profitable using its production and release characteristics?

**Revised Questions:**

**Q1 (Regression + Feature Importance):**
*"What production and release features most strongly influence the magnitude of profitability?"*
- Task: Regression analysis
- Target: `profitability` (continuous)
- Method: Feature importance analysis, SHAP values
- Goal: Identify top drivers of ROI

**Q2 (Classification):**
*"Can we build a model to predict profitability category using only pre-release features?"*
- Task: Multi-class classification
- Target: `profitability_category` (Major_Loss, Loss, Break_Even, Profitable, Highly_Profitable)
- Features: Only data available BEFORE release (budget, genre, runtime, release timing)
- Goal: Help studios make go/no-go decisions

**Key Differences:**
- Q1: Continuous prediction + interpretation → "How much will it make?"
- Q2: Categorical prediction with pre-release constraint → "Should we greenlight this?"

---

## Target Variables Created

### For Profitability Analysis (Q1 & Q2):
```python
1. profitability (continuous): (revenue - budget) / budget
2. is_profitable (binary): profitability > 0
3. profitability_category (ordinal): 5 categories from Major_Loss to Highly_Profitable
4. profit (continuous): revenue - budget (absolute profit)
5. roi (continuous): (revenue / budget) - 1
```

### For Popularity Analysis (Q4):
```python
1. popularity_score (continuous): normalized composite metric
2. is_popular (binary): top 25% popularity
3. popularity_category (ordinal): Low, Medium, High, Very High
4. engagement_score (continuous): popularity × rating
```

### For Rating Analysis:
```python
1. vote_average (continuous): existing rating
2. is_highly_rated (binary): rating ≥ 7.0
3. rating_category (ordinal): Poor, Average, Good, Excellent
```

---

## Output Files

### 1. `tmdb_preprocessed_complete.csv`
- **Purpose:** Complete dataset with all features
- **Use:** Exploratory data analysis, feature selection
- **Contains:** All original + engineered features (~100-150 columns)

### 2. `tmdb_profitability_analysis.csv`
- **Purpose:** Focused dataset for Q1 & Q2
- **Use:** Profitability prediction models
- **Features:** Pre-release features only (budget, genres, companies, release timing)
- **Targets:** Profitability metrics

### 3. `tmdb_popularity_analysis.csv`
- **Purpose:** Focused dataset for Q4
- **Use:** Genre/timing vs popularity analysis
- **Features:** Genre combinations + temporal features
- **Targets:** Popularity metrics

---

## Feature Engineering Summary

### Pre-Release Features (Available Before Movie Release):
- Budget, Runtime
- Genres (binary for each genre)
- Production companies (binary for major studios)
- Release date (year, month, quarter, day of week)
- Season (Winter, Spring, Summer, Fall)
- Holiday/summer release indicators
- Weekend release indicator

### Post-Release Features (Available After Movie Release):
- Revenue, Profit
- Profitability, ROI
- Vote average, Vote count
- Popularity score
- Engagement score

### Engineered Features:
- Genre count (number of genres per movie)
- Major studio count (number of major studios involved)
- Decade (for trend analysis)
- Budget/Revenue/Runtime categories
- Is_blockbuster (high budget + high revenue)
- Popularity/Rating categories

---

## Data Quality Improvements

1. **Removed Invalid Data:**
   - Pre-release films
   - Films with no budget/revenue data
   - Films with insufficient engagement (vote_count < 50)
   - Ultra-low-budget films (< $100k)

2. **Focused Scope:**
   - Modern films only (2000+)
   - Meaningful budget range
   - Sufficient audience engagement

3. **Clean Targets:**
   - No missing values in target variables
   - Clear categories for classification
   - Normalized scores for regression

---

## Next Steps for ML Analysis

### For Q1 (Feature Importance):
```python
Models: Random Forest, XGBoost, Linear Regression
Analysis: Feature importance plots, SHAP values, correlation analysis
Visualization: Feature importance bars, partial dependence plots
```

### For Q2 (Profitability Classification):
```python
Models: Logistic Regression, Random Forest, Gradient Boosting
Evaluation: Accuracy, F1-score, Confusion matrix
Constraint: Use only pre-release features
```

### For Q4 (Genre/Timing vs Popularity):
```python
Analysis: Time series trends, clustering by genre combination
Models: K-means clustering, Time series analysis
Visualization: Trend lines by genre, seasonal patterns, heatmaps
```

---

## Advantages of This Approach

1. ✅ **Cleaner Data:** Focused subset removes noise
2. ✅ **Clear Metrics:** Well-defined popularity and rating measures
3. ✅ **Distinct Questions:** Q1 and Q2 now have different ML tasks
4. ✅ **Practical Value:** Pre-release features enable real-world predictions
5. ✅ **Professor's Guidance:** Follows all recommendations exactly
6. ✅ **Ready for ML:** Three separate datasets for three question types

---

## Summary Statistics (Expected After Preprocessing)

```
📊 Dataset Overview:
- Total movies: ~3,000-4,000
- Time period: 2000-2023
- Features: ~100-150

💰 Profitability:
- Profitable movies: ~60-70%
- Average profitability: ~80-100%
- Median profitability: ~40-60%

⭐ Rating & Popularity:
- Highly rated (≥7.0): ~50-60%
- Popular (top 25%): 25% (by definition)
- Average rating: ~6.5-7.0

🎬 Genres:
- Unique genres: ~20
- Avg genres/movie: 2-3

📅 Temporal:
- Summer releases: ~35%
- Holiday releases: ~15%
- Weekend releases: ~70%
```

---

## Conclusion

This revised preprocessing approach:
1. Addresses all professor feedback points comprehensively
2. Creates focused, high-quality datasets for ML tasks
3. Provides clear metrics for popularity and rating
4. Refines research questions to avoid overlap
5. Uses professor's provided functions correctly
6. Generates actionable insights for film industry decision-making

The team is now ready to proceed with ML modeling on clean, well-defined datasets with clear business objectives.
