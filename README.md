# 💳 AI Expense Categorizer

An AI-powered Expense Classification System that automatically categorizes free-text expense descriptions into structured financial insights using Large Language Models (LLMs).

## 🚀 Project Overview

Managing expenses becomes challenging when users enter transactions as short free-text descriptions such as:

- bought groceries
- paid electricity bill
- uber ride
- dinner with friends

These descriptions are often ambiguous and manually categorizing them can lead to inconsistent tagging and human errors.

This project leverages Generative AI to understand natural language expense descriptions and automatically classify them into:

- Expense Category
- Expense Type
- Confidence Explanation

## ✨ Features

✅ Natural Language Expense Classification

✅ Prompt Engineering Techniques
- Role Prompting
- Few-Shot Prompting
- Chain-of-Thought Prompting
- Explicit Scope Definition

✅ Structured Output Generation using Pydantic

✅ LangChain LCEL Pipeline

✅ Input Preprocessing

✅ Retry Handling with Exponential Backoff

✅ Session Management

✅ Interactive Streamlit UI

✅ Langfuse Tracing & Observability

✅ Prompt Management

✅ AWS EC2 Deployment

## 🏗️ Architecture

User Input
↓
Input Preprocessing
↓
Prompt Engineering
↓
Google Gemini 2.5 Flash
↓
Pydantic Output Parser
↓
Structured Output
↓
Streamlit UI

## 🛠️ Tech Stack

### Frontend
- Streamlit

### LLM
- Google Gemini 2.5 Flash

### Framework
- LangChain LCEL

### Output Validation
- Pydantic

### Observability
- Langfuse

### Cloud Deployment
- AWS EC2

### Programming Language
- Python

## 📂 Project Structure

AI_Expense_Categorizer/

├── main.py

├── prompt.py

├── llm.py

├── parser.py

├── requirements.txt

├── .env

└── README.md

## 📌 Core Components

### main.py

Responsible for:
- Streamlit UI
- Session Management
- Retry Logic
- LangChain Pipeline Execution
- Result Visualization

### prompt.py

Contains Prompt Engineering logic:
- Role Prompting
- Few-Shot Prompting
- Chain-of-Thought Prompting
- Structured Output Instructions

### llm.py

Responsible for:
- Gemini 2.5 Flash Configuration
- API Key Validation
- LLM Initialization

### parser.py

Defines structured output schema using Pydantic.

Output Fields:
- expense_category
- expense_type
- confidence_note

## 📊 Example Input & Output

### Input

bought groceries at supermarket

### Output

Expense Category: Food & Dining

Expense Type: Essential

Confidence Note:
Grocery shopping is a regular household necessity and clearly belongs to Food & Dining.

## 🔍 LangChain LCEL Pipeline

preprocess_input
|
expense_prompt
|
Gemini 2.5 Flash
|
PydanticOutputParser

LCEL (LangChain Expression Language) enables modular and scalable AI workflow development by chaining reusable Runnable components together.

## 📈 Langfuse Integration

This project uses Langfuse for:

- Prompt Tracking
- Request Tracing
- Response Monitoring
- Performance Analysis
- End-to-End Observability

## ☁️ AWS Deployment

The application is successfully deployed on AWS EC2.

Deployment Steps:

1. Launch EC2 Instance
2. Configure Security Groups
3. Clone GitHub Repository
4. Install Dependencies
5. Configure Environment Variables
6. Run Streamlit Application
7. Access Application via Public IP

## 🎯 Learning Outcomes

Through this project, I gained hands-on experience in:

- Generative AI Application Development
- Prompt Engineering
- LangChain LCEL
- LLM Integration
- Structured Output Parsing
- Langfuse Observability
- AWS Cloud Deployment
- Production-Oriented AI Workflows

## 🔮 Future Enhancements

- Multi-language Expense Classification
- Expense Analytics Dashboard
- Database Integration
- User Authentication
- OCR-Based Receipt Processing
- Expense Trend Analysis
- Budget Recommendation System

## 👨‍💻 Author

Hari Krishna

Generative AI & Agentic AI Enthusiast

Passionate about building AI-powered applications using LLMs, LangChain, Cloud Technologies, and Modern AI Engineering Practices.

⭐ If you found this project useful, consider giving it a star on GitHub!
