# -*- coding: utf-8 -*-

"""myapp.py"""

import os
import sys
import logging

import numpy as np
import pandas as pd
import sqlite3
import pickle

import seaborn as sns
import matplotlib.pyplot as plt

import openai
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_experimental.utilities import PythonREPL
from langchain_core.tools import Tool
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

LOGFILE_NAME = "myapp.log"
logger = logging.getLogger(__name__)
## logging.basicConfig(filename=LOGFILE_NAME, encoding='utf-8', level=logging.DEBUG)

logging.basicConfig(filename=LOGFILE_NAME,
                    encoding='utf-8',
                    level=logging.WARNING,
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    filemode='a'  # 'a' to append, 'w' to overwrite
                    )

logger.debug('This message should go to the log file')
logger.info('So should this')
logger.warning('And this, too')
logger.error('And non-ASCII stuff, too, like Øresund and Malmö')


##
## define: class scaffold
## DECODE, UNDRSTAND PICKLE FILE Format and DATA LOAD "
## 

"""
## Assume: data -- the pickle files (listed below) are present in the poject 
## data dir
## (1) company_fundamentals.pkl  -- NIFTY 50 compnay fundamentals i.e. 
##    income, cashflow, balance sheet.
## (2) stock_prices.pk1 -- NIFTY50 open close high low volume data
##
## logFile:  this app logfile is created in the project log dir. Standard python logging is used.
## logLevel: default log level is WARNING. Can be changed
"""

class scaffold:
    def __init__(self, DataDir: str, logFileName: str, logLevel = logging.WARNING):
        self.dataDir = DataDir
        self.logFileName = logFileName
        self.logLevel = logLevel
        self.spdf = pd.DataFrame()
        self.incSt_df = pd.DataFrame()
        self.balSt_df = pd.DataFrame()
        self.cflSt_df = pd.DataFrame()

    def _createDir(self, dir: str) -> None:
         ## directory_path = os.path.join('.', dir)
        try:
            os.makedirs(dir, exist_ok=True)
            print(f"Directory '{dir}' created successfully (or already exists).")
        except OSError as e:
            print(f"Error creating log directory {dir}: {e}")

    def _convert_date(self, date):
        yyyy = date.year
        mm = date.month
        dd = date.day
        if mm<10:
            mm = '0' + str(mm)
        if dd<10:
            dd = '0' + str(dd)
        return f"{yyyy}-{mm}-{dd}"

    ## Extract the stock price data from encoded pickle file
    ##
    def getStockPriceData(self) -> pd.DataFrame:
        stock_prices = None
        pathAndFileName = os.path.join('.', self.dataDir, 'stock_prices.pkl')
        try:
            with open(pathAndFileName, "rb") as spf:
                stock_prices = pickle.load(spf)
        except Exception as e:
            print(f"Error occurred: {e}")
            logger.error("Error occurred: %s", e)
            sys.exit(-1)

        if (isinstance(stock_prices, dict)):
            logging.info("%s is encoded as a dictonary and contains: %d entries", \
                         pathAndFileName, len(stock_prices))
            first_key = next(iter(stock_prices), None)
            if first_key is None:
                logger.error("The encoded dict is Empty in: %s", pathAndFileName)
                print(f"Error dict is Empty in {pathAndFileName}")
                sys.exit(-1)
            if isinstance(stock_prices[first_key], pd.DataFrame):
                logger.info("Each entry of the dict is encoded as a pandas dataframe")
                cNames = stock_prices[first_key].columns.tolist()
                colNames = ['Date'] + cNames
                logging.info(f"the COL NAMES: {colNames}")
                ## print(f"the COL NAMES: {colNames}")
            else:
                logger.error("Encoded Entries of the dict in: %s, is NOT a pandas dataframe. Cannot Decode", pathAndFileName)
                print(f"Encoded Entries of the dict in: {pathAndFileName}, is NOT a pandas dataframe. Cannot Decode")
                sys.exit(-1)
        else:
            logger.error("%s is NOT encoded as a dictonary. Cannot Decode", pathAndFileName)
            print("{pathAndFileName} is is NOT encoded as a dictonary. Cannot Decode")
            sys.exit(-1)

        colNames.append('Symbol')
        self.spdf = pd.DataFrame(columns=colNames)
        ## ['Date', 'Open', 'High', 'Low', 'Close', 'Volume', 'Symbol']

        ## combine the individual company df into one df
        for key in stock_prices.keys():
            tmp_df = stock_prices[key].copy()
            ##print(tmp_df)
            tmp_df.reset_index(inplace=True)
            tmp_df['Symbol'] = key.split('.')[0]
            if tmp_df.empty:
                logger.warning(f"The df is empty... skipping: {key}")
                continue
            else:
                self.spdf = pd.concat([self.spdf, tmp_df], ignore_index=True)

        ## convert the 'yyyy-mm-dd HH:MM:SS' to String yyyy-mm-dd'
        self.spdf['Date'] = self.spdf['Date'].apply(self._convert_date)

        logger.info(f"\n{self.spdf.head(1).to_string()}")
        logger.info(f"\n{self.spdf.tail(1).to_string()}")

        return self.spdf

    ##
    ## Company Fundamentals Data in the pkl file is encoded as
    # (1) dict of Nifty50 companies with keys as <Nifty50 ticker symbol>.NS
    # (2) Each "dict" at the higher level contains second level of
    #       "dict/s" with keys as (compnay fundamentals) i.e.:
    #           Income Statement, Balance Sheet, Cash Flow Statment
    # (3) Each of the second level ""dict" is organised as a "list"
    #       for the duration of data collection.
    ##
    ##def getCompanyFundamentalData(self) -> (pd.DataFrame incSt_df, pd.DataFrame balSt_df, pd.DataFrame cflSt_df):
    def getCompanyFundamentalData(self) :
        compFunda = None
        pathAndFileName = os.path.join('.', self.dataDir, 'company_fundamentals.pkl')
        try:
            with open(pathAndFileName, "rb") as spf:
                compFunda = pickle.load(spf)
        except Exception as e:
            print(f"An unexpected error occurred: {e}")
            logger.error("An error occurred: %s", e)
            sys.exit(-1)

        if (isinstance(compFunda, dict)):
            logging.info("%s is encoded as a dictonary and contains: %d entries", \
                         pathAndFileName, len(compFunda))

            ## any company could be picked. first company picked for ease.
            first_company = next(iter(compFunda), None)
            if first_company is None:
                logger.error("The encoded dict is Empty in: %s", pathAndFileName)
                print(f"Error dict is Empty in {pathAndFileName}")
                sys.exit(-1)
            if isinstance(compFunda[first_company], dict):
                if not compFunda[first_company]:
                    logger.error("Company Fundamental Statements/Records Empty. Cannot Decode")
                    print(f"Company Fundamental Statements/Records Empty. Cannot Decode")
                    sys.exit(-1)
                else:
                    logger.info("Each entry of the top level dict contains second level of dict/s")
                    list_funda_df = []
                    for stmt in compFunda[first_company].keys():
                        list_funda_df.append(stmt)
                        logger.info(f"{stmt}", type(compFunda[first_company][stmt]))
                    logger.info(f"list of all records/statements: {list_funda_df}")
                    print("list of all records/statements: ", list_funda_df)
            else:
                logger.error("Expected Encoding is a dict. However, Encoded Entries are NOT dict. Cannot Decode")
                print(f"Expected Encoding is a dict. However, Encoded Entries are NOT dict. Cannot Decode")
                sys.exit(-1)

            ## The expected order of encoding is
            ## index = 0, income statement
            ## index = 1, balancesheet statement
            ## index = 2, cashflow statement
            first_company_incst_df = pd.DataFrame(compFunda[first_company][list_funda_df[0]])
            print(f"{list_funda_df[0]} shape:", first_company_incst_df.shape)

            first_company_balst_df = pd.DataFrame(compFunda[first_company][list_funda_df[1]])
            first_company_cflst_df = pd.DataFrame(compFunda[first_company][list_funda_df[2]])

            ## combine income statements for all the Nifty50 companies 
            ## into a single df
            colNames = pd.DataFrame(compFunda[first_company][list_funda_df[0]]).columns.tolist()
            logger.info(f"{list_funda_df[0]}: column names: {colNames}")
            self.incSt_df = self._combineDF(compFunda, list_funda_df[0], colNames, first_company_incst_df)

            ## combine balance sheets for all the Nifty50 companies into
            ## a single df
            colNames = pd.DataFrame(compFunda[first_company][list_funda_df[1]]).columns.tolist()
            logger.info(f"{list_funda_df[1]}: column names: {colNames}")
            self.balSt_df = self._combineDF(compFunda, list_funda_df[1], colNames, first_company_balst_df)

            ## combine balance sheets for all the Nifty50 companies into
            ## a single df
            colNames = pd.DataFrame(compFunda[first_company][list_funda_df[2]]).columns.tolist()
            logger.info(f"{list_funda_df[2]}: column names: {colNames}")
            self.cflSt_df = self._combineDF(compFunda, list_funda_df[2], colNames, first_company_cflst_df)

        else:
            logger.error("%s is NOT encoded as a dictonary. Cannot Decode", pathAndFileName)
            print("{pathAndFileName} is is NOT encoded as a dictonary. Cannot Decode")
            sys.exit(-1)

        return (self.incSt_df, self.balSt_df, self.cflSt_df)

    def _convert_accepted_date(self, date):
        return date[:10]

    def _combineDF(self, base_df: pd.DataFrame, whichStmt: str, colNames: list, ref_df: pd.DataFrame) -> pd.DataFrame :
        comb_df = pd.DataFrame(columns=colNames)
        for company in base_df.keys():
            tmp_df = pd.DataFrame(base_df[company][whichStmt]).copy()
            if tmp_df.empty:
                logger.info(f"The df is empty... skipping: {company}")
                continue
            else:
                comb_df = pd.concat([comb_df, tmp_df], ignore_index=True)

        comb_df['symbol'] = comb_df['symbol'].apply(lambda x: x.split('.')[0])

        ## logger.info(f"{whichStmt} df shape: {comb_df.shape}")
        print("")
        print(f"{whichStmt} df shape: {comb_df.shape}")

        # Correct datatype for columns after combine operation
        for i in range(len(comb_df.columns)):
            if comb_df.dtypes.values[i] !=  ref_df.dtypes.values[i]:
                comb_df[comb_df.columns[i]] = \
                        comb_df[comb_df.columns[i]].astype(ref_df.dtypes.values[i])

        ## date handling
        comb_df['acceptedDate'] = comb_df['acceptedDate'].apply(self._convert_accepted_date)

        ## drop that would not add value to our final goal
        comb_df.drop(columns=['link', 'finalLink'], inplace=True)

        return comb_df

##
## define: class mydbSQLite
## Create DB, Create Table, Insert Data 
## 

class mydbSQLite:
    def __init__(self, dbFile):
        self._check_and_delete_file(dbFile)

        ## Create / connect to SQLite database
        self.conn = sqlite3.connect(dbFile)
        self.cursor = self.conn.cursor()
        print("Created DB successfully!")

    def createTablesAddData(self,
                            sp_df: pd.DataFrame,
                            incSt_df: pd.DataFrame,
                            balSt_df: pd.DataFrame,
                            cflSt_df: pd.DataFrame) :

        ##
        ## Create 'stock_prices' table in DB
        ##
        self.conn.execute('''CREATE TABLE IF NOT EXISTS stock_prices(
                      date DATE,
                      open DOUBLE,
                      high DOUBLE,
                      low DOUBLE,
                      close DOUBLE,
                      volume INT,
                      symbol VARCHAR(20));''')

        self.conn.commit()
        print("\nTable 'stock_prices' created successfully!")

        ## Insert data into stock_prices table
        self.conn.executemany('''INSERT INTO stock_prices (date, open, high, low, close, volume, symbol) VALUES (?, ?, ?, ?, ?, ?, ?)''', sp_df.values)
        self.conn.commit()
        print("Data inserted into 'stock_prices' successfully!")

        ##
        ## Create 'income_statement' table and insert data
        ##
        income_table_template = '''CREATE TABLE IF NOT EXISTS income_statement(\n'''
        for i in range(len(incSt_df.columns)):
            if 'date' in str.lower(incSt_df.columns[i]):
                datatype = 'DATE'
            elif 'year' in str.lower(incSt_df.columns[i]):
                datatype = 'INTEGER'
            elif incSt_df.dtypes.values[i] == 'object':
                datatype = 'VARCHAR(20)'
            elif incSt_df.dtypes.values[i] == 'int64':
                datatype = 'INTEGER'
            elif incSt_df.dtypes.values[i] == 'float64':
                datatype = 'DOUBLE'
            else:
                datatype = 'VARCHAR(20)'
            income_table_template += f"      {incSt_df.columns[i]} {datatype}, \n"

        income_table_template = income_table_template[:-3] + f"\n      );"
        self.conn.execute(income_table_template)
        self.conn.commit()
        print("\nTable 'income_statement' created successfully")

        # Form a Insert query for income_statement
        income_insert_template = "\nINSERT INTO income_statement ("
        for i in range(len(incSt_df.columns)):
            income_insert_template += f"{incSt_df.columns[i]}, "
        income_insert_template = income_insert_template[:-2] + f") VALUES (?{', ?'*(len(incSt_df.columns)-1)})\n"

        #Insert income_statement data
        self.conn.executemany(income_insert_template, incSt_df.values)
        self.conn.commit()
        print("Data inserted into 'income_statement' successfully!")

        ##
        ## Create 'balancesheet_statement' table and insert data
        ##
        balancesheet_table_template = '''CREATE TABLE IF NOT EXISTS balancesheet_statement(\n'''
        for i in range(len(balSt_df.columns)):
            if 'date' in str.lower(balSt_df.columns[i]):
                datatype = 'DATE'
            elif 'year' in str.lower(balSt_df.columns[i]):
                datatype = 'INTEGER'
            elif balSt_df.dtypes.values[i] == 'object':
                datatype = 'VARCHAR(20)'
            elif balSt_df.dtypes.values[i] == 'int64':
                datatype = 'INTEGER'
            elif balSt_df.dtypes.values[i] == 'float64':
                datatype = 'DOUBLE'
            else:
                datatype = 'VARCHAR(20)'
            balancesheet_table_template += f"      {balSt_df.columns[i]} {datatype}, \n"

        balancesheet_table_template = balancesheet_table_template[:-3] + f"\n      );"
        self.conn.execute(balancesheet_table_template)
        self.conn.commit()
        print("\nTable 'balancesheet_statement' created successfully")

        # Form a Insert query for balancesheet_statement
        balancesheet_insert_template = "\nINSERT INTO balancesheet_statement ("
        for i in range(len(balSt_df.columns)):
            balancesheet_insert_template += f"{balSt_df.columns[i]}, "
        balancesheet_insert_template = balancesheet_insert_template[:-2] + f") VALUES (?{', ?'*(len(balSt_df.columns)-1)})\n"

        #Insert balancesheet_statement data
        self.conn.executemany(balancesheet_insert_template, balSt_df.values)
        self.conn.commit()
        print("Data inserted into 'balancesheet_statement' successfully!")

        ##
        ## Create 'cashflow_statement' table and insert data
        ##
        cashflow_table_template = '''CREATE TABLE IF NOT EXISTS cashflow_statement(\n'''
        for i in range(len(cflSt_df.columns)):
            if 'date' in str.lower(cflSt_df.columns[i]):
                datatype = 'DATE'
            elif 'year' in str.lower(cflSt_df.columns[i]):
                datatype = 'INTEGER'
            elif cflSt_df.dtypes.values[i] == 'object':
                datatype = 'VARCHAR(20)'
            elif cflSt_df.dtypes.values[i] == 'int64':
                datatype = 'INTEGER'
            elif cflSt_df.dtypes.values[i] == 'float64':
                datatype = 'DOUBLE'
            else:
                datatype = 'VARCHAR(20)'
            cashflow_table_template += f"      {cflSt_df.columns[i]} {datatype}, \n"

        cashflow_table_template = cashflow_table_template[:-3] + f"\n      );"
        self.conn.execute(cashflow_table_template)
        self.conn.commit()
        print("\nTable 'cashflow_statement' created successfully")

        # Form a Insert query for cashflow_statement
        cashflow_insert_template = "\nINSERT INTO cashflow_statement ("
        for i in range(len(cflSt_df.columns)):
            cashflow_insert_template += f"{cflSt_df.columns[i]}, "
        cashflow_insert_template = cashflow_insert_template[:-2] + f") VALUES (?{', ?'*(len(cflSt_df.columns)-1)})\n"

        # Insert cashflow_statement data
        self.conn.executemany(cashflow_insert_template, cflSt_df.values)
        self.conn.commit()
        print("Data inserted into 'cashflow_statement' successfully!")

        return self.conn

    def closedb(self, conn):
        if id(self.conn) == id(conn):
            self.conn.close()
            print("")
            print(f"database connection: {self.conn} closed!")
        else:
            print(f"conn: {conn} does not below to this instance of database")
            print("database connection NOT closed")

    def _check_and_delete_file(self, dbFile):
        # Check if the file exists
        if os.path.isfile(dbFile):
            print(f"File '{dbFile}' found. Deleting...")
            os.remove(dbFile)

##### ---- #####

"""
## load data from pickle file
## create 4 dataframes:
##
## (1) stock_prices
##
## Company Fundamentals
##
## (2) income_statement
## (3) balancesheet_statment
## (4) cashflow_statement
"""

## instantiate the class

print("Python version:")
print(sys.version)

print("\n")

## instantiate scaffold class
scf = scaffold("data", "abcd", logging.WARNING)

## read stock_prices.pkl and create the corresponding df
spdf = scf.getStockPriceData()

## print(spdf.head(1))

## read company_fundamentals.pkl and create the corresponding df
(income_df, balance_df, cashflow_df) = scf.getCompanyFundamentalData()

## print(income_df.head(1))
## print(balance_df.head(1))
## print(cashflow_df.head(1))

""" CREATE DB TABLES and INSERT DATA """ 

# --- SQLite DB ---
DB_FILE = "stock_db.sqlite"

myDB = mydbSQLite(DB_FILE)
myConn = myDB.createTablesAddData(spdf, income_df, balance_df, cashflow_df)

myDB.closedb(myConn)


### DATA BUILD and DB BUILD COMPLETE ###



### LLM  and PROMPT related  ###

"""**Load the LLM**"""

# Save the key in Colab's Secrets then load from there
## import os
## from google.colab import userdata

## os.environ['GROQ_API_KEY'] = userdata.get("GROQ_API_KEY")  

my_model = "openai/gpt-oss-20b"

## llm client

llm = ChatGroq(
    model_name = my_model,
    temperature=0
    )

print(llm.model_name)

"""**BUILD PROMPT and CHAIN for User Query CLASSIFICATION**"""

## prompt for classification

template_classification = """
Given the user request below, classify it as either being about `Need SQL`, `Non SQL`, or `Other`.
If the user request requires some data to be fetched from the database tables then classify it as `Need SQL`.
If the user request does not requires any data to be fetched from the database but instead need information on what type of data is present inside the database tables then classify it as `Non SQL`.
If the user request looks out of the context then classify it as `Other`.

The databse has following tables:
CREATE TABLE IF NOT EXISTS stock_prices (date DATE, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume INT, symbol VARCHAR(20));
CREATE TABLE IF NOT EXISTS income_statement( date DATE, symbol VARCHAR(20), reportedCurrency VARCHAR(20), cik VARCHAR(20), fillingDate DATE, acceptedDate DATE, calendarYear INTEGER, period VARCHAR(20), revenue INTEGER, costOfRevenue INTEGER, grossProfit INTEGER, grossProfitRatio DOUBLE, researchAndDevelopmentExpenses INTEGER, generalAndAdministrativeExpenses INTEGER, sellingAndMarketingExpenses INTEGER, sellingGeneralAndAdministrativeExpenses INTEGER, otherExpenses INTEGER, operatingExpenses INTEGER, costAndExpenses INTEGER, interestIncome INTEGER, interestExpense INTEGER, depreciationAndAmortization INTEGER, ebitda INTEGER, ebitdaratio DOUBLE, operatingIncome INTEGER, operatingIncomeRatio DOUBLE, totalOtherIncomeExpensesNet INTEGER, incomeBeforeTax INTEGER, incomeBeforeTaxRatio DOUBLE, incomeTaxExpense INTEGER, netIncome INTEGER, netIncomeRatio DOUBLE, eps DOUBLE, epsdiluted DOUBLE, weightedAverageShsOut INTEGER, weightedAverageShsOutDil INTEGER );
CREATE TABLE IF NOT EXISTS balancesheet_statement( date DATE, symbol VARCHAR(20), reportedCurrency VARCHAR(20), cik VARCHAR(20), fillingDate DATE, acceptedDate DATE, calendarYear INTEGER, period VARCHAR(20), cashAndCashEquivalents INTEGER, shortTermInvestments INTEGER, cashAndShortTermInvestments INTEGER, netReceivables INTEGER, inventory INTEGER, otherCurrentAssets INTEGER, totalCurrentAssets INTEGER, propertyPlantEquipmentNet INTEGER, goodwill INTEGER, intangibleAssets INTEGER, goodwillAndIntangibleAssets INTEGER, longTermInvestments INTEGER, taxAssets INTEGER, otherNonCurrentAssets INTEGER, totalNonCurrentAssets INTEGER, otherAssets INTEGER, totalAssets INTEGER, accountPayables INTEGER, shortTermDebt INTEGER, taxPayables INTEGER, deferredRevenue INTEGER, otherCurrentLiabilities INTEGER, totalCurrentLiabilities INTEGER, longTermDebt INTEGER, deferredRevenueNonCurrent INTEGER, deferredTaxLiabilitiesNonCurrent INTEGER, otherNonCurrentLiabilities INTEGER, totalNonCurrentLiabilities INTEGER, otherLiabilities INTEGER, capitalLeaseObligations INTEGER, totalLiabilities VARCHAR(20), preferredStock VARCHAR(20), commonStock VARCHAR(20), retainedEarnings VARCHAR(20), accumulatedOtherComprehensiveIncomeLoss VARCHAR(20), othertotalStockholdersEquity VARCHAR(20), totalStockholdersEquity VARCHAR(20), totalEquity VARCHAR(20), totalLiabilitiesAndStockholdersEquity VARCHAR(20), minorityInterest VARCHAR(20), totalLiabilitiesAndTotalEquity VARCHAR(20), totalInvestments VARCHAR(20), totalDebt VARCHAR(20), netDebt VARCHAR(20) );
CREATE TABLE IF NOT EXISTS cashflow_statement( date DATE, symbol VARCHAR(20), reportedCurrency VARCHAR(20), cik VARCHAR(20), fillingDate DATE, acceptedDate DATE, calendarYear INTEGER, period VARCHAR(20), netIncome INTEGER, depreciationAndAmortization INTEGER, deferredIncomeTax INTEGER, stockBasedCompensation INTEGER, changeInWorkingCapital INTEGER, accountsReceivables INTEGER, inventory INTEGER, accountsPayables INTEGER, otherWorkingCapital INTEGER, otherNonCashItems INTEGER, netCashProvidedByOperatingActivities INTEGER, investmentsInPropertyPlantAndEquipment INTEGER, acquisitionsNet INTEGER, purchasesOfInvestments INTEGER, salesMaturitiesOfInvestments INTEGER, otherInvestingActivites INTEGER, netCashUsedForInvestingActivites INTEGER, debtRepayment INTEGER, commonStockIssued INTEGER, commonStockRepurchased INTEGER, dividendsPaid INTEGER, otherFinancingActivites INTEGER, netCashUsedProvidedByFinancingActivities INTEGER, effectOfForexChangesOnCash INTEGER, netChangeInCash INTEGER, cashAtEndOfPeriod INTEGER, cashAtBeginningOfPeriod INTEGER, operatingCashFlow INTEGER, capitalExpenditure INTEGER, freeCashFlow INTEGER );
The 'symbol' column in each table contains the companies names in capital letters.

Do not respond with more than two words.

Request: {request}
Classification:
"""

PROMPT_FOR_CLASSIFICATION = PromptTemplate(input_variables=["request"], template=template_classification)

# Classification Chain
clf_chain = (PROMPT_FOR_CLASSIFICATION
             | llm
             | StrOutputParser() 
             )

## Test Classify query

response0 = clf_chain.invoke({"request": "Need open, high prices for any ten ICICIBANK  records"})
print(response0)

"""**BUILD PROMPT and CHAIN for SQL QUERY Generation**"""

## prompt for SQL Query Generation

template_sql_qgen = """
You are a SQLite expert. Given an input request, return a syntactically correct SQLite query to run.
Unless the user specifies in the question a specific number of examples to obtain, query for at most 5 results using the LIMIT clause as per SQLite. You can order the results to return the most informative data in the database. Format the results as a table nicely.
Never query for all columns from a table. You must query only the columns that are needed to answer the question. Wrap each column name in double quotes (") to denote them as delimited identifiers.
Pay attention to use only the column names you can see in the tables below. Be careful to not query for columns that do not exist. Also, pay attention to which column is in which table.
Pay attention to use date('now') function to get the current date, if the question involves "today".
Do not return any new columns nor perform aggregation on columns. Return only the columns present in tables and further aggregations will be done by python code in later steps.
The databse currently have data of Nifty 50 constituents, and the symbol column includes the ticker representing the stock.
Once you start generating sql queries make sure that you only use correct ticker symbol for filtering and restrict yourself to use only current Nifty 50 constituents.
If user asks for unique companies symbols present in table then do not limit the output.

Only use the following tables:
CREATE TABLE IF NOT EXISTS stock_prices (date DATE, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume INT, symbol VARCHAR(20));
CREATE TABLE IF NOT EXISTS income_statement( date DATE, symbol VARCHAR(20), reportedCurrency VARCHAR(20), cik VARCHAR(20), fillingDate DATE, acceptedDate DATE, calendarYear INTEGER, period VARCHAR(20), revenue INTEGER, costOfRevenue INTEGER, grossProfit INTEGER, grossProfitRatio DOUBLE, researchAndDevelopmentExpenses INTEGER, generalAndAdministrativeExpenses INTEGER, sellingAndMarketingExpenses INTEGER, sellingGeneralAndAdministrativeExpenses INTEGER, otherExpenses INTEGER, operatingExpenses INTEGER, costAndExpenses INTEGER, interestIncome INTEGER, interestExpense INTEGER, depreciationAndAmortization INTEGER, ebitda INTEGER, ebitdaratio DOUBLE, operatingIncome INTEGER, operatingIncomeRatio DOUBLE, totalOtherIncomeExpensesNet INTEGER, incomeBeforeTax INTEGER, incomeBeforeTaxRatio DOUBLE, incomeTaxExpense INTEGER, netIncome INTEGER, netIncomeRatio DOUBLE, eps DOUBLE, epsdiluted DOUBLE, weightedAverageShsOut INTEGER, weightedAverageShsOutDil INTEGER );
CREATE TABLE IF NOT EXISTS balancesheet_statement( date DATE, symbol VARCHAR(20), reportedCurrency VARCHAR(20), cik VARCHAR(20), fillingDate DATE, acceptedDate DATE, calendarYear INTEGER, period VARCHAR(20), cashAndCashEquivalents INTEGER, shortTermInvestments INTEGER, cashAndShortTermInvestments INTEGER, netReceivables INTEGER, inventory INTEGER, otherCurrentAssets INTEGER, totalCurrentAssets INTEGER, propertyPlantEquipmentNet INTEGER, goodwill INTEGER, intangibleAssets INTEGER, goodwillAndIntangibleAssets INTEGER, longTermInvestments INTEGER, taxAssets INTEGER, otherNonCurrentAssets INTEGER, totalNonCurrentAssets INTEGER, otherAssets INTEGER, totalAssets INTEGER, accountPayables INTEGER, shortTermDebt INTEGER, taxPayables INTEGER, deferredRevenue INTEGER, otherCurrentLiabilities INTEGER, totalCurrentLiabilities INTEGER, longTermDebt INTEGER, deferredRevenueNonCurrent INTEGER, deferredTaxLiabilitiesNonCurrent INTEGER, otherNonCurrentLiabilities INTEGER, totalNonCurrentLiabilities INTEGER, otherLiabilities INTEGER, capitalLeaseObligations INTEGER, totalLiabilities VARCHAR(20), preferredStock VARCHAR(20), commonStock VARCHAR(20), retainedEarnings VARCHAR(20), accumulatedOtherComprehensiveIncomeLoss VARCHAR(20), othertotalStockholdersEquity VARCHAR(20), totalStockholdersEquity VARCHAR(20), totalEquity VARCHAR(20), totalLiabilitiesAndStockholdersEquity VARCHAR(20), minorityInterest VARCHAR(20), totalLiabilitiesAndTotalEquity VARCHAR(20), totalInvestments VARCHAR(20), totalDebt VARCHAR(20), netDebt VARCHAR(20) );
CREATE TABLE IF NOT EXISTS cashflow_statement( date DATE, symbol VARCHAR(20), reportedCurrency VARCHAR(20), cik VARCHAR(20), fillingDate DATE, acceptedDate DATE, calendarYear INTEGER, period VARCHAR(20), netIncome INTEGER, depreciationAndAmortization INTEGER, deferredIncomeTax INTEGER, stockBasedCompensation INTEGER, changeInWorkingCapital INTEGER, accountsReceivables INTEGER, inventory INTEGER, accountsPayables INTEGER, otherWorkingCapital INTEGER, otherNonCashItems INTEGER, netCashProvidedByOperatingActivities INTEGER, investmentsInPropertyPlantAndEquipment INTEGER, acquisitionsNet INTEGER, purchasesOfInvestments INTEGER, salesMaturitiesOfInvestments INTEGER, otherInvestingActivites INTEGER, netCashUsedForInvestingActivites INTEGER, debtRepayment INTEGER, commonStockIssued INTEGER, commonStockRepurchased INTEGER, dividendsPaid INTEGER, otherFinancingActivites INTEGER, netCashUsedProvidedByFinancingActivities INTEGER, effectOfForexChangesOnCash INTEGER, netChangeInCash INTEGER, cashAtEndOfPeriod INTEGER, cashAtBeginningOfPeriod INTEGER, operatingCashFlow INTEGER, capitalExpenditure INTEGER, freeCashFlow INTEGER );
The 'symbol' column in each table contains the companies names in capital letters.

Output in JSON format with below key:
- sql_query

Request: {request}
"""

PROMPT_SQL_QGEN = PromptTemplate(input_variables=["request"], template=template_sql_qgen)

# Create Class for Custom Object using Pydantic
from pydantic import BaseModel, Field

class SQLQuery(BaseModel):
    sql_query: str = Field(description="The SQL query generated by the model")

# Set up a parser + inject instructions into the prompt template.
from langchain_core.output_parsers import PydanticOutputParser
pydantic_sql_parser = PydanticOutputParser(pydantic_object=SQLQuery)

## SQL Query Generation Chain
sql_chain = (PROMPT_SQL_QGEN
             | llm
             | pydantic_sql_parser    # more usable format
             )

## Test Generate sql query
response1 = sql_chain.invoke({"request": "Need open, high prices for any ten ICICIBANK records"})
print(response1)

"""**Defn cmd line TOOLS that LLM can use**"""

### Python tool for code execution
python_repl = PythonREPL()
repl_tool = Tool(
    name="python_repl",
    description="A Python shell. Use this to execute python commands. Input should be a valid python command. If you want to see the output of a value, you should print it out with `print(...)`.",
    func=python_repl.run,
)

## Test python cmd line shell
repl_tool.run("1+1")

"""**BUILD PROMPT and  CODE CHAIN for INSIGHTS from DB**"""

## !mkdir "./figures"

## Create Chain for Insights Generation

template_draw_insights = """
Use the following pieces of user request and sql query to generate python code that should first load the required data from 'stock_db.sqlite' database and
then show insights related to that data. If the generated insights contains a figure or plot then that should be saved inside the 'figures' directory.
If there is some tables or numerical values as insights then those should be printed out explicitely using print statement along with their description.
If you don't know the answer, just say that you don't know, don't try to make up an answer.

Request: {request}
Sql query: {sql_query}

Generate and return the python code only, and NO Additional Text.
"""

PROMPT_DRAW_INSIGHTS = PromptTemplate(input_variables=["request", "sql_query"], template=template_draw_insights)

# Code Generation Chain
code_chain = (PROMPT_DRAW_INSIGHTS
              | llm
              | StrOutputParser() 
              )

## Combine cmd line tool code chain and SQL Query Chain ==>
## so that we LLM writes code,
## uses the cmd line python shell
## and draws insights from DB

sql_code_chain = {
    "request": lambda x: x["request"],
    "sql_query": lambda x: sql_chain.invoke(x["request"]).sql_query
    } | code_chain

"""**BUILD PROMPT and CHAIN for Additional Info / any Suggestion from LLM**

"""

## Build Prompt for any additional info / suggestion from the DB

template_additional_info = """
Use the following pieces of user request and database details to generate suggestions for user to ask for useful insights from the database.
Suggestion should not be more than 4 lines.
If you don't know the answer, just say that you don't know, don't try to make up an answer.

SQLite database has following tables:
CREATE TABLE IF NOT EXISTS stock_prices (date DATE, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume INT, symbol VARCHAR(20));
CREATE TABLE IF NOT EXISTS income_statement( date DATE, symbol VARCHAR(20), reportedCurrency VARCHAR(20), cik VARCHAR(20), fillingDate DATE, acceptedDate DATE, calendarYear INTEGER, period VARCHAR(20), revenue INTEGER, costOfRevenue INTEGER, grossProfit INTEGER, grossProfitRatio DOUBLE, researchAndDevelopmentExpenses INTEGER, generalAndAdministrativeExpenses INTEGER, sellingAndMarketingExpenses INTEGER, sellingGeneralAndAdministrativeExpenses INTEGER, otherExpenses INTEGER, operatingExpenses INTEGER, costAndExpenses INTEGER, interestIncome INTEGER, interestExpense INTEGER, depreciationAndAmortization INTEGER, ebitda INTEGER, ebitdaratio DOUBLE, operatingIncome INTEGER, operatingIncomeRatio DOUBLE, totalOtherIncomeExpensesNet INTEGER, incomeBeforeTax INTEGER, incomeBeforeTaxRatio DOUBLE, incomeTaxExpense INTEGER, netIncome INTEGER, netIncomeRatio DOUBLE, eps DOUBLE, epsdiluted DOUBLE, weightedAverageShsOut INTEGER, weightedAverageShsOutDil INTEGER );
CREATE TABLE IF NOT EXISTS balancesheet_statement( date DATE, symbol VARCHAR(20), reportedCurrency VARCHAR(20), cik VARCHAR(20), fillingDate DATE, acceptedDate DATE, calendarYear INTEGER, period VARCHAR(20), cashAndCashEquivalents INTEGER, shortTermInvestments INTEGER, cashAndShortTermInvestments INTEGER, netReceivables INTEGER, inventory INTEGER, otherCurrentAssets INTEGER, totalCurrentAssets INTEGER, propertyPlantEquipmentNet INTEGER, goodwill INTEGER, intangibleAssets INTEGER, goodwillAndIntangibleAssets INTEGER, longTermInvestments INTEGER, taxAssets INTEGER, otherNonCurrentAssets INTEGER, totalNonCurrentAssets INTEGER, otherAssets INTEGER, totalAssets INTEGER, accountPayables INTEGER, shortTermDebt INTEGER, taxPayables INTEGER, deferredRevenue INTEGER, otherCurrentLiabilities INTEGER, totalCurrentLiabilities INTEGER, longTermDebt INTEGER, deferredRevenueNonCurrent INTEGER, deferredTaxLiabilitiesNonCurrent INTEGER, otherNonCurrentLiabilities INTEGER, totalNonCurrentLiabilities INTEGER, otherLiabilities INTEGER, capitalLeaseObligations INTEGER, totalLiabilities VARCHAR(20), preferredStock VARCHAR(20), commonStock VARCHAR(20), retainedEarnings VARCHAR(20), accumulatedOtherComprehensiveIncomeLoss VARCHAR(20), othertotalStockholdersEquity VARCHAR(20), totalStockholdersEquity VARCHAR(20), totalEquity VARCHAR(20), totalLiabilitiesAndStockholdersEquity VARCHAR(20), minorityInterest VARCHAR(20), totalLiabilitiesAndTotalEquity VARCHAR(20), totalInvestments VARCHAR(20), totalDebt VARCHAR(20), netDebt VARCHAR(20) );
CREATE TABLE IF NOT EXISTS cashflow_statement( date DATE, symbol VARCHAR(20), reportedCurrency VARCHAR(20), cik VARCHAR(20), fillingDate DATE, acceptedDate DATE, calendarYear INTEGER, period VARCHAR(20), netIncome INTEGER, depreciationAndAmortization INTEGER, deferredIncomeTax INTEGER, stockBasedCompensation INTEGER, changeInWorkingCapital INTEGER, accountsReceivables INTEGER, inventory INTEGER, accountsPayables INTEGER, otherWorkingCapital INTEGER, otherNonCashItems INTEGER, netCashProvidedByOperatingActivities INTEGER, investmentsInPropertyPlantAndEquipment INTEGER, acquisitionsNet INTEGER, purchasesOfInvestments INTEGER, salesMaturitiesOfInvestments INTEGER, otherInvestingActivites INTEGER, netCashUsedForInvestingActivites INTEGER, debtRepayment INTEGER, commonStockIssued INTEGER, commonStockRepurchased INTEGER, dividendsPaid INTEGER, otherFinancingActivites INTEGER, netCashUsedProvidedByFinancingActivities INTEGER, effectOfForexChangesOnCash INTEGER, netChangeInCash INTEGER, cashAtEndOfPeriod INTEGER, cashAtBeginningOfPeriod INTEGER, operatingCashFlow INTEGER, capitalExpenditure INTEGER, freeCashFlow INTEGER );
The 'symbol' column in each table contains the companies names in capital letters.

{request}

Generate suggestion:
"""

PROMPT_ADDITIONAL_INFO = PromptTemplate(input_variables=["request"], template=template_additional_info)

# additinal info / suggestion  Chain
additional_info_chain = (PROMPT_ADDITIONAL_INFO
             | llm
             | StrOutputParser()
             )

"""**BUILD PROMPT and CHAIN for NON SQL related / GENERAL Query**"""

## Build Prompt for Generating Response for NoN SQL related / General queries about the data stored in DB

template_qgeneral = """
Use the following user request and database details to generate appropriate response describing the data stored inside the database.
Response should not be more than 10 lines.
If you don't know the answer, just say that you don't know, don't try to make up an answer.

SQLite database has following tables:
CREATE TABLE IF NOT EXISTS stock_prices (date DATE, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume INT, symbol VARCHAR(20));
CREATE TABLE IF NOT EXISTS income_statement( date DATE, symbol VARCHAR(20), reportedCurrency VARCHAR(20), cik VARCHAR(20), fillingDate DATE, acceptedDate DATE, calendarYear INTEGER, period VARCHAR(20), revenue INTEGER, costOfRevenue INTEGER, grossProfit INTEGER, grossProfitRatio DOUBLE, researchAndDevelopmentExpenses INTEGER, generalAndAdministrativeExpenses INTEGER, sellingAndMarketingExpenses INTEGER, sellingGeneralAndAdministrativeExpenses INTEGER, otherExpenses INTEGER, operatingExpenses INTEGER, costAndExpenses INTEGER, interestIncome INTEGER, interestExpense INTEGER, depreciationAndAmortization INTEGER, ebitda INTEGER, ebitdaratio DOUBLE, operatingIncome INTEGER, operatingIncomeRatio DOUBLE, totalOtherIncomeExpensesNet INTEGER, incomeBeforeTax INTEGER, incomeBeforeTaxRatio DOUBLE, incomeTaxExpense INTEGER, netIncome INTEGER, netIncomeRatio DOUBLE, eps DOUBLE, epsdiluted DOUBLE, weightedAverageShsOut INTEGER, weightedAverageShsOutDil INTEGER );
CREATE TABLE IF NOT EXISTS balancesheet_statement( date DATE, symbol VARCHAR(20), reportedCurrency VARCHAR(20), cik VARCHAR(20), fillingDate DATE, acceptedDate DATE, calendarYear INTEGER, period VARCHAR(20), cashAndCashEquivalents INTEGER, shortTermInvestments INTEGER, cashAndShortTermInvestments INTEGER, netReceivables INTEGER, inventory INTEGER, otherCurrentAssets INTEGER, totalCurrentAssets INTEGER, propertyPlantEquipmentNet INTEGER, goodwill INTEGER, intangibleAssets INTEGER, goodwillAndIntangibleAssets INTEGER, longTermInvestments INTEGER, taxAssets INTEGER, otherNonCurrentAssets INTEGER, totalNonCurrentAssets INTEGER, otherAssets INTEGER, totalAssets INTEGER, accountPayables INTEGER, shortTermDebt INTEGER, taxPayables INTEGER, deferredRevenue INTEGER, otherCurrentLiabilities INTEGER, totalCurrentLiabilities INTEGER, longTermDebt INTEGER, deferredRevenueNonCurrent INTEGER, deferredTaxLiabilitiesNonCurrent INTEGER, otherNonCurrentLiabilities INTEGER, totalNonCurrentLiabilities INTEGER, otherLiabilities INTEGER, capitalLeaseObligations INTEGER, totalLiabilities VARCHAR(20), preferredStock VARCHAR(20), commonStock VARCHAR(20), retainedEarnings VARCHAR(20), accumulatedOtherComprehensiveIncomeLoss VARCHAR(20), othertotalStockholdersEquity VARCHAR(20), totalStockholdersEquity VARCHAR(20), totalEquity VARCHAR(20), totalLiabilitiesAndStockholdersEquity VARCHAR(20), minorityInterest VARCHAR(20), totalLiabilitiesAndTotalEquity VARCHAR(20), totalInvestments VARCHAR(20), totalDebt VARCHAR(20), netDebt VARCHAR(20) );
CREATE TABLE IF NOT EXISTS cashflow_statement( date DATE, symbol VARCHAR(20), reportedCurrency VARCHAR(20), cik VARCHAR(20), fillingDate DATE, acceptedDate DATE, calendarYear INTEGER, period VARCHAR(20), netIncome INTEGER, depreciationAndAmortization INTEGER, deferredIncomeTax INTEGER, stockBasedCompensation INTEGER, changeInWorkingCapital INTEGER, accountsReceivables INTEGER, inventory INTEGER, accountsPayables INTEGER, otherWorkingCapital INTEGER, otherNonCashItems INTEGER, netCashProvidedByOperatingActivities INTEGER, investmentsInPropertyPlantAndEquipment INTEGER, acquisitionsNet INTEGER, purchasesOfInvestments INTEGER, salesMaturitiesOfInvestments INTEGER, otherInvestingActivites INTEGER, netCashUsedForInvestingActivites INTEGER, debtRepayment INTEGER, commonStockIssued INTEGER, commonStockRepurchased INTEGER, dividendsPaid INTEGER, otherFinancingActivites INTEGER, netCashUsedProvidedByFinancingActivities INTEGER, effectOfForexChangesOnCash INTEGER, netChangeInCash INTEGER, cashAtEndOfPeriod INTEGER, cashAtBeginningOfPeriod INTEGER, operatingCashFlow INTEGER, capitalExpenditure INTEGER, freeCashFlow INTEGER );
The 'symbol' column in each table contains the companies names in capital letters.

{request}

Generate response:
"""

PROMPT_QGENERAL = PromptTemplate(input_variables=["request"], template=template_qgeneral)

# Non SQL / General Response Chain
general_chain = (PROMPT_QGENERAL
              | llm
              | StrOutputParser()
              )


"""**FRONT END CHAT BOT**"""

import chainlit as cl

@cl.on_chat_start            # for actions to happen when the chat starts
async def main():
    msg = """Welcome to Nifty50 FundaAssist App 
    Get insights to Nifty50 company's: 2011 - 2024
    BalanceSheet, IncomeStatement, Cashflow and historical stock prices.
    Enter a query such as:
    show top 5 stocks by free cash flow in the last fiscal year
    Show me the revenue of IT companies in the past 3 years."""

    await cl.Message(content=msg).send()

@cl.on_message               # for actions to happen whenever user enters a message
async def main(message: cl.Message):

    # print(f"User Input: {message.content}")

    # Remove any files from 'figures' directory
    for filename in os.listdir('figures'):
        file_path = os.path.join('figures', filename)
        if os.path.isfile(file_path) and filename != '__init__.py':
            os.remove(file_path)  # Remove file

    # Route the user request to necessary chain
    clf_label = clf_chain.invoke({"request": message.content})

    if "need sql" in clf_label.lower():
        ## Generate code for insights
        code_response = sql_code_chain.invoke({"request": message.content})
        # print(code_response)
        ## Execute code
        output = repl_tool.run(code_response)
        # print(output)
    elif "non sql" in clf_label.lower():
        output = general_chain.invoke({"request": message.content})
    else:
        output = "The request is out of context."

    # Generate suggestions
    suggest = additional_info_chain.invoke({"request": message.content})

    # If image is present inside 'figures' directory then Send the plot image to the chat
    if len(os.listdir('figures')) > 1:
        for imgfile in os.listdir('figures'):
            print(imgfile)
            if os.path.isfile(os.path.join('figures', imgfile)) and imgfile != '__init__.py':
                # Attach the image to the message and send response, image, and suggestions
                image = cl.Image(path="./figures/"+imgfile, name="image1", size="large", display="inline")
                await cl.Message(
                    content=f"Response: \n{output}",
                    elements=[image]
                    ).send()
                await cl.Message(content=f"Further suggestions: \n{suggest}",).send()
    else:
        # Send response and suggestions
        await cl.Message(content=f"Response: \n{output}",).send()
        await cl.Message(content=f"Further suggestions: \n{suggest}",).send()

