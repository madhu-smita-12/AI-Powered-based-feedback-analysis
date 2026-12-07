import os
import psycopg2
from dotenv import load_dotenv

load_dotenv()

def connect_db():
    try:
        connection = psycopg2.connect(
            host="localhost",
            database="customer_feedback_db",
            user="postgres",
            password=os.getenv("12032007mss"),
            port="5432"
        )
        print("Database connected successfully!")
        return connection

    except Exception as e:
        print("Database connection failed:", e)
        return None