import pandas as pd
from database.db_connection import connect_db


def get_saved_reviews():

    connection = connect_db()

    if connection is None:
        return pd.DataFrame()

    try:
        query = """
            SELECT
                id,
                review_text,
                aspect,
                sentiment,
                confidence,
                created_at
            FROM customer_reviews
            ORDER BY id DESC;
        """

        df = pd.read_sql_query(query, connection)

        return df

    except Exception as e:
        print("Error retrieving reviews:", e)
        return pd.DataFrame()

    finally:
        connection.close()