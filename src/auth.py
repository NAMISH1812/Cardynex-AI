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

    email,

    password
):

    # -----------------------------
    # Check Existing Username
    # -----------------------------

    cursor.execute(

        """
        SELECT *
        FROM users
        WHERE username = ?
        """,

        (username,)
    )

    existing_user = cursor.fetchone()

    if existing_user:

        return False

    # -----------------------------
    # Hash Password
    # -----------------------------

    hashed_password = bcrypt.hashpw(

        password.encode('utf-8'),

        bcrypt.gensalt()
    )

    # -----------------------------
    # Insert New User
    # -----------------------------

    cursor.execute(

        """
        INSERT INTO users (

            username,

            name,

            email,

            password

        )

        VALUES (?, ?, ?, ?)
        """,

        (

            username,

            name,

            email,

            hashed_password
        )
    )

    conn.commit()

    return True

# -----------------------------
# Login User
# -----------------------------

def login_user(

    username,

    password
):

    # -----------------------------
    # Fetch User Password
    # -----------------------------

    cursor.execute(

        """
        SELECT password
        FROM users
        WHERE username = ?
        """,

        (username,)
    )

    user = cursor.fetchone()

    # -----------------------------
    # User Not Found
    # -----------------------------

    if not user:

        return False

    stored_password = user[0]

    # -----------------------------
    # Verify Password
    # -----------------------------

    if bcrypt.checkpw(

        password.encode('utf-8'),

        stored_password
    ):

        return True

    return False