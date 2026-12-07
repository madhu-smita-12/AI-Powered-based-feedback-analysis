from database.db_connection import connect_db

def save_review(review_text, aspect, sentiment, confidence):

    connection = connect_db()

    if connection is None:
        return False

    cursor = None

    try:
        cursor = connection.cursor()

        query = """
            INSERT INTO customer_reviews
            (review_text, aspect, sentiment, confidence)
            SELECT %s, %s, %s, %s
            WHERE NOT EXISTS (
                SELECT 1
                FROM customer_reviews
                WHERE review_text = %s
                AND aspect = %s
            );
        """

        cursor.execute(
            query,
            (
                review_text,
                aspect,
                sentiment,
                confidence,
                review_text,
                aspect
            )
        )

        inserted = cursor.rowcount == 1

        connection.commit()

        return inserted

    except Exception as e:
        connection.rollback()
        print("Error saving review:", e)
        return False

    finally:
        if cursor:
            cursor.close()

        connection.close()
