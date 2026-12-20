from httpx import get
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from backend.database.conn import engine


def get_company_names() -> list[str]:
    """
    gets the names of all the companies with documents in the database as a list of str
    Returns:
        company_name_list (list[str]): all distinct company names present in the database
    """
    with Session(engine) as session:
        get_company_names_query =   """
                                    SELECT DISTINCT(company_name)
                                    FROM doc_artifacts
                                    """
        company_name_list = session.execute(text(get_company_names_query)).fetchall()
    company_name_list = [row[0] for row in company_name_list]
    return company_name_list
