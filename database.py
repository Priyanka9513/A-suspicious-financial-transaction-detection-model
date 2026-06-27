import pymysql.cursors

def get_connection():
    conn = pymysql.connect(
        host="localhost",       # your DB host
        user="root",            # your DB user
        password="",            # your DB password
        database="transaction", # your DB name
        cursorclass=pymysql.cursors.DictCursor  # ✅ Return results as dictionaries
    )
    return conn