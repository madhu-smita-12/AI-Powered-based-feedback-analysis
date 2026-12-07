from database.db_connection import connect_db

connection = connect_db()

if connection:
    print("Connection test successful!")
    connection.close()
else:
    print("Connection test failed!")