import os

from sqlalchemy import URL, create_engine


_REQUIRED_VARIABLES = {
    "AIRLINE_DB_USER": "MySQL username",
    "AIRLINE_DB_PASSWORD": "MySQL password",
}


def create_mysql_engine():
    """Create the project MySQL engine from environment variables."""
    missing_variables = [
        variable
        for variable in _REQUIRED_VARIABLES
        if not os.getenv(variable)
    ]

    if missing_variables:
        descriptions = ", ".join(
            f"{variable} ({_REQUIRED_VARIABLES[variable]})"
            for variable in missing_variables
        )
        raise RuntimeError(
            "Missing required database environment variables: "
            f"{descriptions}"
        )

    connection_url = URL.create(
        drivername="mysql+pymysql",
        username=os.environ["AIRLINE_DB_USER"],
        password=os.environ["AIRLINE_DB_PASSWORD"],
        host=os.getenv("AIRLINE_DB_HOST", "localhost"),
        port=int(os.getenv("AIRLINE_DB_PORT", "3306")),
        database=os.getenv("AIRLINE_DB_NAME", "airline"),
    )

    return create_engine(connection_url)
