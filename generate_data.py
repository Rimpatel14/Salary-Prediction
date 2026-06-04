"""
generate_data.py
Generates a realistic synthetic Employee Salary dataset in Indian Rupees (₹).
"""

import numpy as np
import pandas as pd

np.random.seed(42)
N = 8000

JOB_TITLES = [
    # Tech
    "Software Engineer", "Senior Software Engineer", "Data Scientist",
    "Data Analyst", "Machine Learning Engineer", "AI Engineer",
    "DevOps Engineer", "Cloud Architect", "Backend Developer",
    "Frontend Developer", "Full Stack Developer", "Mobile App Developer",
    "Android Developer", "iOS Developer", "Embedded Systems Engineer",
    "Network Engineer", "Cybersecurity Analyst", "Blockchain Developer",
    "Game Developer", "QA Engineer", "Database Administrator",
    "System Administrator", "IT Support Engineer", "ERP Consultant",
    # Data & Analytics
    "Business Intelligence Analyst", "Data Engineer", "Statistician",
    "Research Scientist", "Computer Vision Engineer",
    # Management
    "Product Manager", "Project Manager", "Program Manager",
    "Scrum Master", "IT Manager", "CTO", "Engineering Manager",
    # Business
    "Business Analyst", "Operations Manager", "Supply Chain Manager",
    "Logistics Manager", "Procurement Manager",
    # Finance
    "Finance Analyst", "Financial Controller", "Investment Banker",
    "Chartered Accountant", "Actuary", "Risk Analyst", "Auditor",
    "Tax Consultant",
    # Marketing & Sales
    "Marketing Manager", "Digital Marketing Specialist", "SEO Specialist",
    "Content Strategist", "Brand Manager", "Sales Executive",
    "Sales Manager", "Business Development Manager", "CRM Specialist",
    # HR
    "HR Manager", "HR Business Partner", "Talent Acquisition Specialist",
    "Training & Development Manager", "Compensation & Benefits Manager",
    # Design
    "UX Designer", "UI Designer", "Graphic Designer", "Product Designer",
    "3D Animator",
    # Other
    "Legal Advisor", "Compliance Officer", "Corporate Lawyer",
    "Management Consultant", "Strategy Analyst",
    "Civil Engineer", "Mechanical Engineer", "Electrical Engineer",
    "Chemical Engineer", "Biomedical Engineer",
    "Doctor", "Pharmacist", "Nurse",
    "Teacher", "Professor", "Journalist", "Content Writer",
    "Architect", "Interior Designer",
]

EDUCATION_LEVELS = ["High School", "Bachelor's", "Master's", "PhD"]
GENDERS = ["Male", "Female"]

# Base salaries in Indian Rupees (annual CTC)
BASE_SALARY = {
    "Software Engineer": 800000,
    "Senior Software Engineer": 1400000,
    "Data Scientist": 1000000,
    "Data Analyst": 600000,
    "Machine Learning Engineer": 1200000,
    "AI Engineer": 1300000,
    "DevOps Engineer": 900000,
    "Cloud Architect": 1500000,
    "Backend Developer": 850000,
    "Frontend Developer": 750000,
    "Full Stack Developer": 900000,
    "Mobile App Developer": 800000,
    "Android Developer": 750000,
    "iOS Developer": 780000,
    "Embedded Systems Engineer": 700000,
    "Network Engineer": 600000,
    "Cybersecurity Analyst": 950000,
    "Blockchain Developer": 1100000,
    "Game Developer": 700000,
    "QA Engineer": 550000,
    "Database Administrator": 700000,
    "System Administrator": 550000,
    "IT Support Engineer": 400000,
    "ERP Consultant": 800000,
    "Business Intelligence Analyst": 750000,
    "Data Engineer": 950000,
    "Statistician": 700000,
    "Research Scientist": 900000,
    "Computer Vision Engineer": 1100000,
    "Product Manager": 1200000,
    "Project Manager": 900000,
    "Program Manager": 1100000,
    "Scrum Master": 800000,
    "IT Manager": 1000000,
    "CTO": 3000000,
    "Engineering Manager": 1800000,
    "Business Analyst": 650000,
    "Operations Manager": 750000,
    "Supply Chain Manager": 800000,
    "Logistics Manager": 650000,
    "Procurement Manager": 700000,
    "Finance Analyst": 650000,
    "Financial Controller": 1200000,
    "Investment Banker": 1500000,
    "Chartered Accountant": 900000,
    "Actuary": 1100000,
    "Risk Analyst": 750000,
    "Auditor": 600000,
    "Tax Consultant": 700000,
    "Marketing Manager": 800000,
    "Digital Marketing Specialist": 550000,
    "SEO Specialist": 450000,
    "Content Strategist": 500000,
    "Brand Manager": 750000,
    "Sales Executive": 500000,
    "Sales Manager": 900000,
    "Business Development Manager": 950000,
    "CRM Specialist": 600000,
    "HR Manager": 700000,
    "HR Business Partner": 750000,
    "Talent Acquisition Specialist": 550000,
    "Training & Development Manager": 650000,
    "Compensation & Benefits Manager": 700000,
    "UX Designer": 750000,
    "UI Designer": 650000,
    "Graphic Designer": 450000,
    "Product Designer": 800000,
    "3D Animator": 500000,
    "Legal Advisor": 900000,
    "Compliance Officer": 800000,
    "Corporate Lawyer": 1200000,
    "Management Consultant": 1300000,
    "Strategy Analyst": 900000,
    "Civil Engineer": 550000,
    "Mechanical Engineer": 600000,
    "Electrical Engineer": 620000,
    "Chemical Engineer": 600000,
    "Biomedical Engineer": 650000,
    "Doctor": 1200000,
    "Pharmacist": 500000,
    "Nurse": 350000,
    "Teacher": 350000,
    "Professor": 800000,
    "Journalist": 450000,
    "Content Writer": 400000,
    "Architect": 650000,
    "Interior Designer": 550000,
}

EDU_MULTIPLIER = {
    "High School": 0.70,
    "Bachelor's": 1.0,
    "Master's": 1.25,
    "PhD": 1.50,
}

ages       = np.random.randint(21, 60, N)
years_exp  = np.clip(ages - np.random.randint(18, 24, N), 0, 35)
job_titles = np.random.choice(list(BASE_SALARY.keys()), N)
education  = np.random.choice(EDUCATION_LEVELS, N, p=[0.10, 0.50, 0.30, 0.10])
gender     = np.random.choice(GENDERS, N)

salaries = []
for i in range(N):
    base        = BASE_SALARY[job_titles[i]]
    edu_mult    = EDU_MULTIPLIER[education[i]]
    exp_bonus   = years_exp[i] * 30000
    age_bonus   = (ages[i] - 21) * 5000
    gender_adj  = -15000 if gender[i] == "Female" else 0
    noise       = np.random.normal(0, base * 0.08)
    salary      = base * edu_mult + exp_bonus + age_bonus + gender_adj + noise
    salaries.append(max(200000, round(salary, -3)))   # floor ₹2L, round to nearest 1000

df = pd.DataFrame({
    "Age": ages,
    "Gender": gender,
    "Education Level": education,
    "Job Title": job_titles,
    "Years of Experience": years_exp,
    "Salary": salaries,
})

df.to_csv("data/salary_data.csv", index=False)
print(f"Dataset saved: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"Job titles: {df['Job Title'].nunique()}")
print(df.head())
print("\nSalary stats (₹):")
print(df["Salary"].describe())
