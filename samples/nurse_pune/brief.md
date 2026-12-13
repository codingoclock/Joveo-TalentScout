# Talent Market Brief: Nurse — Pune

**Target Currency:** INR

## Executive Summary
The market for Nurse in Pune shows active recruitment across 16 distinct employers with 34 relevant postings analyzed. Note that compensation confidence is low, as salary data is disclosed in only 9 postings.

## Hiring Outlook: **Favourable**
Contained employer demand (~2 estimated relevant roles, 16 distinct employers) suggests a favourable market.

## Market Insights
- **Demand** (`Confidence: High` | `n=34`): Recruitment activity is steady, with 8 postings added in the last 7 days and 28 postings added in the last 30 days.
- **Compensation** (`Confidence: Low` | `n=9`): Disclosed annual salaries range from a minimum of 350,000 INR to a maximum of 3,900,000 INR, with a median of 600,000 INR.
- **Skills** (`Confidence: Low` | `n=0`): Specific skill data is currently unavailable, resulting in a low confidence rating for this dimension.

## Key Metrics (Computed in Python)
- **Relevant Postings:** 34 / 58 fetched (58.6%)
- **Estimated Relevant Market:** ~2 (Estimated relevant market (~2) = primary title 'Nurse' total_count (10) x primary query relevant share (20.0%); search was broadened (2x).)
- **Recency (7d / 14d / 30d):** 8 (23.5%) / 15 (44.1%) / 28 (82.3%)
- **Distinct Employers:** 16 (Top: NHS Ayrshire & Arran (5), Apollo Group (5), Jupiter Hospital (4), 2coms (4), Hospital staff (2))

## Recommendations
- **Recommended Job Title:** Nurse
- **Salary Band (INR, annual):** Median 600,000 | Middle 50% 420,000–2,160,000 (Disclosed in 9 postings, 26.5%) — *Low confidence: only 9 disclosed salaries*
- **Top Skills for Job Description:** None extracted

## Run Notes
- **Postings Fetched / Analysed:** 58 / 34
- **Clarification Questions Asked:** None
- **Clarification Answers:** None
- **Broaden Steps:** 2
- **Assumptions & Limitations:**
  - Adzuna sort_by=relevance used (avoids date-sort recency bias); recency reflects active postings within max_days_old.
  - Broaden step 1: expanded title_variants=['Nurse', 'Staff Nurse', 'Registered Nurse'] and max_days_old=30->60.
  - Broaden step 2: widened location from 'Pune' to country-wide (in) and relaxed seniority filter.
  - Estimated relevant market (~2) = primary title 'Nurse' total_count (10) x primary query relevant share (20.0%); search was broadened (2x).
  - Adzuna provides no candidate-supply data; outlook reflects employer demand and posting velocity only.
  - Skill extraction is based on Adzuna description snippets (not full job descriptions); skill confidence is capped at Medium.

---
*Data source: [Adzuna Jobs API](https://www.adzuna.com/) (description snippets only; ML-predicted salaries excluded from disclosed pay).*
