import bcrypt
from src.database import (
    conn,
    cursor
)

# -----------------------------
# Register User
# -----------------------------

def register_user(
    username,
    name,
    password
):

    hashed_password = bcrypt.hashpw(
        password.encode(),
        bcrypt.gensalt()
    )

    try:

        cursor.execute(

            """
            INSERT INTO users (
                username,
                name,
                password
            )

            VALUES (?, ?, ?)
            """,

            (
                username,
                name,
                hashed_password
            )
        )

        conn.commit()

        return True

    except:

        return False


# -----------------------------
# Login User
# -----------------------------

def login_user(
    username,
    password
):

    cursor.execute(

        """
        SELECT * FROM users
        WHERE username=?
        """,

        (username,)
    )

    user = cursor.fetchone()

    if user:

        stored_password = user[3]

        if bcrypt.checkpw(
            password.encode(),
            stored_password
        ):

            return True

    return False