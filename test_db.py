from database import get_connection

def test_database():
    conn = get_connection()
    cursor = conn.cursor()

    # ✅ Check an existing table (like users)
    cursor.execute("SELECT * FROM users LIMIT 5")
    rows = cursor.fetchall()

    conn.close()
    return rows

if __name__ == "__main__":
    data = test_database()
    print("Test Query Output:\n", data)