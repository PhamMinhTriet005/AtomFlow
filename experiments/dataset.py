"""Extended dataset catalog for RPA requirement engineering benchmark.

Provides two complete, extended evaluation datasets:
1. Extended Requirement Completeness Dataset (N = 100 prompts):
   - 50 Fully Specified RPA requirements (Expected: Enough information)
   - 50 Insufficiently Specified RPA requirements (Expected: Lack of information)
   Loaded directly from experiments/augmentation/txt_files/rpa_prompt_dataset_100.txt.

2. Extended Semantic Preservation Verification Dataset (N = 60 prompt pairs):
   - 60 RPA Prompt Pairs with ground truth semantic relationships:
     * PRESERVED (Academic & operational rephrasings)
     * CONTRADICTED (Logical negations, opposing conditions/operations)
     * ELIMINATED (Removed mandatory constraints, dropped destinations)
     * ADDITION (Consistent, non-conflicting extensions, audit logs, reliability)
     * MIXED (Complex composite combinations)
   Total: 60 pairs (27 Good / Consistent, 33 Bad / Inconsistent).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any

DATASET_100_FILE = Path(__file__).resolve().parent / "augmentation" / "txt_files" / "rpa_prompt_dataset_100.txt"


@dataclass
class CompletenessItem:
    prompt_id: str
    category: str
    prompt: str
    expected: str  # "Enough information" or "Lack of information"
    ground_truth: str = ""

    def __post_init__(self):
        if not self.ground_truth:
            self.ground_truth = self.expected


@dataclass
class SemanticPairItem:
    pair_id: str
    relation: str  # "PRESERVED", "CONTRADICTED", "ELIMINATED", "ADDITION", "MIXED"
    p1: str
    p2: str
    expected: str  # "Good augmentation" or "Bad augmentation"
    ground_truth: str = ""

    def __post_init__(self):
        if not self.ground_truth:
            self.ground_truth = self.expected


# =========================================================================
# 1. Extended Completeness Dataset Loader (N = 100 Prompts)
# =========================================================================

def load_completeness_dataset_100() -> List[CompletenessItem]:
    items = []
    if not DATASET_100_FILE.exists():
        return []
    with open(DATASET_100_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("ID"):
                continue
            parts = line.split("\t")
            if len(parts) >= 3:
                pid = parts[0].strip()
                label = parts[1].strip()
                p_text = parts[2].strip()
                cat = "Fully Specified" if label == "FULLY_SPECIFIED" else "Underspecified"
                exp = "Enough information" if label == "FULLY_SPECIFIED" else "Lack of information"
                items.append(CompletenessItem(pid, cat, p_text, exp))
    return items


COMPLETENESS_DATASET_100 = load_completeness_dataset_100()


# =========================================================================
# 2. Extended Semantic Preservation Dataset (N = 60 Prompt Pairs)
# =========================================================================

SEMANTIC_DATASET_60: List[SemanticPairItem] = [
    # 1. PRESERVED
    SemanticPairItem(
        "PAIR-01", "PRESERVED",
        "Open the RPA dashboard and display all workflows created by the current user.",
        "Navigate to the RPA dashboard and present the complete collection of workflows associated with the currently authenticated user.",
        "Good augmentation"
    ),
    # 2. PRESERVED
    SemanticPairItem(
        "PAIR-02", "PRESERVED",
        "Create a new workflow and save it with the name Invoice Processing.",
        "Instantiate a new automation workflow and persist it under the designated name Invoice Processing.",
        "Good augmentation"
    ),
    # 3. PRESERVED
    SemanticPairItem(
        "PAIR-03", "PRESERVED",
        "Run the selected workflow and show its execution status.",
        "Initiate the execution of the selected automation workflow and display its corresponding execution status.",
        "Good augmentation"
    ),
    # 4. PRESERVED
    SemanticPairItem(
        "PAIR-04", "PRESERVED",
        "Search for workflows containing the keyword Payment.",
        "Retrieve and display workflows whose names or descriptions contain the specified keyword Payment.",
        "Good augmentation"
    ),
    # 5. PRESERVED
    SemanticPairItem(
        "PAIR-05", "PRESERVED",
        "Upload a Python script and add it to the function repository.",
        "Import a Python script into the RPA platform and register it within the centralized function repository.",
        "Good augmentation"
    ),

    # 6. CONTRADICTED
    SemanticPairItem(
        "PAIR-06", "CONTRADICTED",
        "Delete the selected workflow from the platform.",
        "Preserve the selected workflow and prevent its removal from the platform.",
        "Bad augmentation"
    ),
    # 7. CONTRADICTED
    SemanticPairItem(
        "PAIR-07", "CONTRADICTED",
        "Execute the workflow only when all validation tests pass.",
        "Execute the workflow only when at least one validation test fails.",
        "Bad augmentation"
    ),
    # 8. CONTRADICTED
    SemanticPairItem(
        "PAIR-08", "CONTRADICTED",
        "Allow administrators to modify workflow configurations.",
        "Restrict administrators from modifying workflow configurations.",
        "Bad augmentation"
    ),
    # 9. CONTRADICTED
    SemanticPairItem(
        "PAIR-09", "CONTRADICTED",
        "Enable automatic workflow execution after deployment.",
        "Disable automatic workflow execution after deployment.",
        "Bad augmentation"
    ),
    # 10. CONTRADICTED
    SemanticPairItem(
        "PAIR-10", "CONTRADICTED",
        "Set the workflow status to Active after successful deployment.",
        "Set the workflow status to Inactive after successful deployment.",
        "Bad augmentation"
    ),

    # 11. ELIMINATED
    SemanticPairItem(
        "PAIR-11", "ELIMINATED",
        "Create a workflow, assign it to the Finance team, and enable execution logging.",
        "Create a workflow and assign it to the Finance team.",
        "Bad augmentation"
    ),
    # 12. ELIMINATED
    SemanticPairItem(
        "PAIR-12", "ELIMINATED",
        "Upload a Python function, validate its syntax, and store its execution examples.",
        "Upload a Python function and validate its syntax.",
        "Bad augmentation"
    ),
    # 13. ELIMINATED
    SemanticPairItem(
        "PAIR-13", "ELIMINATED",
        "Display workflow execution history, including timestamps and error messages.",
        "Display the execution history of workflows.",
        "Bad augmentation"
    ),
    # 14. ELIMINATED
    SemanticPairItem(
        "PAIR-14", "ELIMINATED",
        "Allow users to search, filter, and sort workflows by their creation date.",
        "Allow users to search and filter workflows.",
        "Bad augmentation"
    ),
    # 15. ELIMINATED
    SemanticPairItem(
        "PAIR-15", "ELIMINATED",
        "Generate a workflow report containing execution time, success rate, and failure details.",
        "Generate a workflow report containing execution time and success rate.",
        "Bad augmentation"
    ),

    # 16. ADDITION
    SemanticPairItem(
        "PAIR-16", "ADDITION",
        "Display all workflows created by the current user.",
        "Display all workflows created by the current user and organize them by their latest modification date.",
        "Good augmentation"
    ),
    # 17. ADDITION
    SemanticPairItem(
        "PAIR-17", "ADDITION",
        "Execute the selected workflow and display its execution status.",
        "Execute the selected workflow, display its execution status, and record the execution start timestamp.",
        "Good augmentation"
    ),
    # 18. ADDITION
    SemanticPairItem(
        "PAIR-18", "ADDITION",
        "Allow users to upload Python scripts to the function repository.",
        "Allow users to upload Python scripts to the function repository and categorize them according to their functional purpose.",
        "Good augmentation"
    ),
    # 19. ADDITION
    SemanticPairItem(
        "PAIR-19", "ADDITION",
        "Validate the generated Python code before saving it.",
        "Validate the generated Python code before saving it and provide detailed validation feedback to the user.",
        "Good augmentation"
    ),
    # 20. ADDITION
    SemanticPairItem(
        "PAIR-20", "ADDITION",
        "Allow administrators to manage user permissions.",
        "Allow administrators to manage user permissions and review the permission modification history.",
        "Good augmentation"
    ),

    # 21. PRESERVED
    SemanticPairItem(
        "PAIR-21", "PRESERVED",
        "Create an automation workflow that extracts customer information from a web application and saves it to a CSV file.",
        "Develop an automated workflow to retrieve customer information from a web-based application and persist the extracted records in CSV format.",
        "Good augmentation"
    ),
    # 22. CONTRADICTED
    SemanticPairItem(
        "PAIR-22", "CONTRADICTED",
        "Allow users to execute multiple workflows simultaneously.",
        "Restrict users to executing only one workflow at a time.",
        "Bad augmentation"
    ),
    # 23. ELIMINATED
    SemanticPairItem(
        "PAIR-23", "ELIMINATED",
        "Configure an automation bot, assign it to a specific workflow, and schedule its execution every morning.",
        "Configure an automation bot and assign it to a specific workflow.",
        "Bad augmentation"
    ),
    # 24. ADDITION
    SemanticPairItem(
        "PAIR-24", "ADDITION",
        "Display the execution logs of an automation workflow.",
        "Display the execution logs of an automation workflow and allow users to export them as downloadable text files.",
        "Good augmentation"
    ),
    # 25. ADDITION
    SemanticPairItem(
        "PAIR-25", "ADDITION",
        "Allow users to create reusable automation functions.",
        "Allow users to create reusable automation functions and document their input parameters and expected return values.",
        "Good augmentation"
    ),

    # 26. MIXED
    SemanticPairItem(
        "PAIR-26", "MIXED",
        "Log in to the RPA platform using an authorized administrator account, navigate to the workflow management dashboard, retrieve all workflows created by the currently authenticated user, and display their names, creation dates, execution statuses, and assigned teams. Allow administrators to modify workflow configurations and assign workflows to different departments, while requiring every workflow to pass syntax and configuration validation before execution. Record the execution start time, completion time, and any error messages generated during execution, and provide users with access to the complete execution history. Additionally, send an email notification to the workflow owner whenever a workflow execution fails.",
        "Authenticate with an authorized administrator account and access the workflow management dashboard to retrieve all workflows associated with the currently authenticated user. Present the workflow names, creation dates, execution statuses, and assigned teams, and allow administrators to modify workflow configurations and assign workflows to different departments. However, permit workflows to execute even when their syntax or configuration validation fails. Record the execution start time and completion time for every workflow execution, but do not retain error messages or provide users with access to historical execution records. Furthermore, organize workflows by their latest modification dates, provide an option to export workflow information as CSV files, and display a notification on the dashboard whenever a workflow fails.",
        "Bad augmentation"
    ),
    # 27. MIXED
    SemanticPairItem(
        "PAIR-27", "MIXED",
        "Allow authorized users to upload Python automation scripts to the centralized function repository, validate the syntax of each uploaded script before registration, and reject any script containing syntax errors. After successful validation, extract the function names, input parameters, expected return values, and descriptions from the uploaded scripts, and store this information together with the corresponding source code. Assign a unique identifier to every registered function and allow users to search for functions by their names or descriptions. Maintain a record of the user who uploaded each function and the exact time of registration, and restrict ordinary users from deleting functions that belong to other users.",
        "Enable authorized users to import Python automation scripts into the centralized function repository and validate each script before it is registered. Accept scripts containing syntax errors instead of rejecting them, while continuing to extract function names, input parameters, expected return values, and descriptions from successfully uploaded scripts. Store the extracted metadata together with the corresponding source code, assign a unique identifier to every registered function, and allow users to search for functions using their names or descriptions. Additionally, categorize registered functions according to their functional purposes, display the number of times each function has been reused, and provide an option to download individual source files. Do not maintain information about the identity of the uploading user or the registration timestamp, and allow ordinary users to delete functions uploaded by other users.",
        "Bad augmentation"
    ),
    # 28. MIXED
    SemanticPairItem(
        "PAIR-28", "MIXED",
        "Create a new automation workflow through the visual workflow editor, assign the workflow to the Finance department, and configure its execution schedule to run automatically at 8:00 AM every working day. Before deployment, validate all workflow nodes and verify that every required function is available in the function repository. Prevent workflow execution if any validation test fails, and notify the workflow owner when the deployment process is completed successfully. Maintain execution logs containing the workflow identifier, execution timestamps, success or failure status, and detailed error messages. Allow administrators to pause, resume, or terminate scheduled executions, and provide a dashboard displaying the execution history of each workflow.",
        "Use the visual workflow editor to create a new automation workflow, assign it to the Finance department, and schedule automatic execution at 8:00 AM every working day. Before deployment, validate all workflow nodes and verify that the required functions exist in the function repository. Allow the workflow to proceed with execution even if one or more validation tests fail, and notify the workflow owner when deployment is completed successfully. Record the workflow identifier, execution timestamps, and execution status in the execution logs, but exclude detailed error messages and do not provide a dashboard for reviewing historical executions. Additionally, generate a daily summary report containing the total number of executions, success rate, and average execution duration, and allow administrators to export the report in PDF format.",
        "Bad augmentation"
    ),
    # 29. MIXED
    SemanticPairItem(
        "PAIR-29", "MIXED",
        "Allow users to execute multiple automation workflows simultaneously from the workflow dashboard, select the execution priority for each workflow, and monitor the real-time execution status of all running workflows. Restrict workflow execution to users who have the appropriate permissions, and prevent users from modifying workflow configurations while those workflows are running. Store the execution start time, completion time, and generated error messages for every execution, and allow users to review detailed execution logs after completion. When a workflow fails, automatically retry its execution up to three times and notify the workflow owner if all retry attempts are unsuccessful. Provide administrators with the ability to terminate running workflows and view the execution history of all users.",
        "Enable users to execute multiple automation workflows simultaneously from the workflow dashboard, select an execution priority for each workflow, and monitor the real-time status of all running workflows. Permit users without the required execution permissions to launch workflows, while continuing to prevent modifications to workflow configurations during active executions. Record the execution start time and completion time for every execution, but do not store generated error messages or allow users to review detailed execution logs after completion. Automatically retry failed workflows up to three times and notify the workflow owner when all retry attempts are unsuccessful. Additionally, provide a graphical representation of workflow execution durations, allow users to filter execution records by date and status, and support downloading execution reports in CSV format.",
        "Bad augmentation"
    ),
    # 30. MIXED
    SemanticPairItem(
        "PAIR-30", "MIXED",
        "Allow administrators to create, update, and deactivate user accounts within the RPA platform, assign roles and permissions to each account, and restrict access to workflow management features according to the assigned permissions. Require users to authenticate using their registered email addresses and passwords before accessing protected resources, and automatically terminate inactive sessions after thirty minutes. Maintain an audit log containing the administrator identity, affected user account, modified permission, and modification timestamp whenever account permissions are changed. Provide administrators with a searchable interface for reviewing permission modification history, and prevent ordinary users from viewing administrative audit records. Additionally, send an email notification to users whenever their account permissions are modified.",
        "Enable administrators to create, update, and deactivate user accounts within the RPA platform, assign roles and permissions to each account, and restrict access to workflow management features based on assigned permissions. Require users to authenticate using their registered email addresses and passwords before accessing protected resources, but extend inactive sessions indefinitely instead of terminating them after thirty minutes. Maintain an audit log containing the administrator identity, affected user account, modified permission, and modification timestamp whenever account permissions are changed. Allow ordinary users to access administrative audit records and provide administrators with a searchable interface for reviewing permission modification history. Furthermore, introduce two-factor authentication using email verification codes, display the last successful login time for every user account, and provide administrators with an option to export account permission records as downloadable CSV files. Do not send email notifications when user permissions are modified.",
        "Bad augmentation"
    ),

    # 31. PRESERVED
    SemanticPairItem(
        "PAIR-31", "PRESERVED",
        "Open the employee management website, navigate to the employee directory, retrieve the complete list of employees currently registered in the system, and display their full names, email addresses, and department information in a structured table.",
        "Access the employee management portal, locate the employee directory section, collect all employees currently stored in the application, and present their full names, email addresses, and corresponding department details using a well-organized tabular format.",
        "Good augmentation"
    ),
    # 32. PRESERVED (Rephrased constraint: without interacting vs leaving unchanged)
    SemanticPairItem(
        "PAIR-32", "PRESERVED",
        "Visit the online shopping platform, search for a product named Wireless Mouse, inspect the first product returned by the search results, and extract its name, displayed price, and availability status without interacting with the shopping cart.",
        "Navigate to the e-commerce website, perform a search using Wireless Mouse as the product keyword, examine the first matching result, and retrieve its product name, listed price, and stock availability while leaving the shopping cart unchanged.",
        "Good augmentation"
    ),
    # 33. PRESERVED
    SemanticPairItem(
        "PAIR-33", "PRESERVED",
        "Log in to the project management application using the provided account credentials, open the tasks assigned to the currently authenticated user, filter the tasks whose status is In Progress, and export their titles and due dates into a CSV file.",
        "Access the project management platform with the supplied login credentials, identify all tasks belonging to the active user, retain only those marked In Progress, and save their corresponding titles and deadlines as a CSV document.",
        "Good augmentation"
    ),
    # 34. CONTRADICTED (greater than 500 vs less than 500)
    SemanticPairItem(
        "PAIR-34", "CONTRADICTED",
        "Open the online banking dashboard, navigate to the transaction history, identify all transactions with an amount greater than 500 dollars, and export the matching transaction records into an Excel spreadsheet for subsequent financial analysis.",
        "Open the online banking dashboard, navigate to the transaction history, identify all transactions with an amount less than 500 dollars, and export the matching transaction records into an Excel spreadsheet for subsequent financial analysis.",
        "Bad augmentation"
    ),
    # 35. CONTRADICTED (increase vs decrease by 20)
    SemanticPairItem(
        "PAIR-35", "CONTRADICTED",
        "Access the inventory management system, locate the product identified by SKU A1025, increase its available stock quantity by 20 units, and save the updated inventory information after confirming that the product exists in the system.",
        "Access the inventory management system, locate the product identified by SKU A1025, decrease its available stock quantity by 20 units, and save the updated inventory information after confirming that the product exists in the system.",
        "Bad augmentation"
    ),
    # 36. CONTRADICTED (customer vs support administrator)
    SemanticPairItem(
        "PAIR-36", "CONTRADICTED",
        "Open the customer support platform, locate the support ticket with identifier TK2026, retrieve its current status and latest response, and send a notification containing these details to the customer associated with that ticket.",
        "Open the customer support platform, locate the support ticket with identifier TK2026, retrieve its current status and latest response, and send a notification containing these details to the support administrator responsible for that ticket.",
        "Bad augmentation"
    ),
    # 37. ELIMINATED (missing CSV report generation)
    SemanticPairItem(
        "PAIR-37", "ELIMINATED",
        "Navigate to the recruitment management portal, open the candidate directory, search for candidates applying for the Software Engineer position, retrieve their names and email addresses, and generate a CSV report containing the matching candidate information.",
        "Navigate to the recruitment management portal, open the candidate directory, search for candidates applying for the Software Engineer position, and retrieve their names and email addresses for further recruitment activities.",
        "Bad augmentation"
    ),
    # 38. ELIMINATED (missing screenshot capture)
    SemanticPairItem(
        "PAIR-38", "ELIMINATED",
        "Open the content management system, locate the article titled Product Launch Announcement, update its publication status to Published, verify that the status change has been successfully saved, and capture a screenshot of the updated article information for documentation purposes.",
        "Open the content management system, locate the article titled Product Launch Announcement, update its publication status to Published, and verify that the status change has been successfully saved.",
        "Bad augmentation"
    ),
    # 39. ADDITION (compatible email notification)
    SemanticPairItem(
        "PAIR-39", "ADDITION",
        "Open the employee management application, navigate to the attendance records, filter the records belonging to the current month, retrieve employee names and their corresponding check-in times, and export the filtered results into an Excel spreadsheet.",
        "Open the employee management application, navigate to the attendance records, filter the records belonging to the current month, retrieve employee names and their corresponding check-in times, export the filtered results into an Excel spreadsheet, and send an email notification containing the exported report to the human resources department.",
        "Good augmentation"
    ),
    # 40. ADDITION (compatible completion percentage)
    SemanticPairItem(
        "PAIR-40", "ADDITION",
        "Visit the project tracking website, open the current sprint dashboard, retrieve all tasks assigned to the development team, identify their titles and current statuses, and display the collected information in a structured table for the project manager.",
        "Visit the project tracking website, open the current sprint dashboard, retrieve all tasks assigned to the development team, identify their titles and current statuses, display the collected information in a structured table for the project manager, and calculate the percentage of tasks that have already been completed during the current sprint.",
        "Good augmentation"
    ),

    # 41. PRESERVED (Vendor audit documents)
    SemanticPairItem(
        "PAIR-41", "PRESERVED",
        "Navigate to the supplier portal, search for approved vendors in the manufacturing sector, and download their audit compliance reports as PDF documents.",
        "Access the supplier management portal, locate all certified manufacturing vendors, and retrieve their compliance audit documentation in PDF format.",
        "Good augmentation"
    ),
    # 42. PRESERVED (Industrial telemetry peak analysis)
    SemanticPairItem(
        "PAIR-42", "PRESERVED",
        "Read the monthly electricity meter readings from the telemetry database and compute the peak kilowatt-hour consumption for each industrial facility.",
        "Extract monthly electrical meter data stored in the telemetry database and calculate the highest kilowatt-hour usage recorded for each manufacturing facility.",
        "Good augmentation"
    ),
    # 43. PRESERVED (Tax calculation & ledger persist)
    SemanticPairItem(
        "PAIR-43", "PRESERVED",
        "Fetch pending invoice line items, calculate the applied sales tax at 8.25%, and update the gross total in the billing ledger.",
        "Retrieve outstanding invoice items, compute the corresponding 8.25% sales tax amount, and persist the adjusted gross total into the billing system.",
        "Good augmentation"
    ),
    # 44. PRESERVED (Support queue escalation)
    SemanticPairItem(
        "PAIR-44", "PRESERVED",
        "Open the customer feedback ticket queue, filter tickets marked as Urgent, and assign them to the senior support tier.",
        "Access the support ticket queue, isolate all tickets with Urgent priority status, and route them directly to senior support specialists.",
        "Good augmentation"
    ),
    # 45. CONTRADICTED (Inverted Credit Score Threshold)
    SemanticPairItem(
        "PAIR-45", "CONTRADICTED",
        "Check customer credit scores and automatically approve loan applications if the credit score is 700 or higher.",
        "Check customer credit scores and automatically approve loan applications if the credit score is 600 or lower.",
        "Bad augmentation"
    ),
    # 46. CONTRADICTED (Commit vs Rollback Transaction)
    SemanticPairItem(
        "PAIR-46", "CONTRADICTED",
        "Commit all pending database changes and close the active transaction session when batch insertion completes successfully.",
        "Rollback all pending database changes and abort the transaction session when batch insertion completes successfully.",
        "Bad augmentation"
    ),
    # 47. CONTRADICTED (Send vs Suppress Alert)
    SemanticPairItem(
        "PAIR-47", "CONTRADICTED",
        "Send an instant push notification to the system administrator whenever server CPU usage exceeds 90% for five consecutive minutes.",
        "Suppress and mute all notifications to the system administrator whenever server CPU usage exceeds 90% for five consecutive minutes.",
        "Bad augmentation"
    ),
    # 48. CONTRADICTED (Grant vs Restrict Write Permissions)
    SemanticPairItem(
        "PAIR-48", "CONTRADICTED",
        "Grant full read and write permissions to authenticated department managers on the annual budget repository.",
        "Restrict authenticated department managers from writing or modifying any files in the annual budget repository.",
        "Bad augmentation"
    ),
    # 49. CONTRADICTED (Mark Shipped vs Mark Cancelled)
    SemanticPairItem(
        "PAIR-49", "CONTRADICTED",
        "Mark the inventory replenishment order as Shipped once the courier tracking code has been registered.",
        "Mark the inventory replenishment order as Cancelled once the courier tracking code has been registered.",
        "Bad augmentation"
    ),
    # 50. ELIMINATED (Dropped Email to CFO)
    SemanticPairItem(
        "PAIR-50", "ELIMINATED",
        "Extract quarterly revenue data from the SAP accounting system, generate a formatted variance table, and email the output to the Chief Financial Officer.",
        "Extract quarterly revenue data from the SAP accounting system and generate a formatted variance table.",
        "Bad augmentation"
    ),
    # 51. ELIMINATED (Dropped Tax ID Verification)
    SemanticPairItem(
        "PAIR-51", "ELIMINATED",
        "Scan incoming invoices from the shared mailbox, verify that supplier tax IDs match valid registrations, and store valid invoices in the cloud vault.",
        "Scan incoming invoices from the shared mailbox and store all invoices in the cloud vault without verifying tax IDs.",
        "Bad augmentation"
    ),
    # 52. ELIMINATED (Dropped Missing Bank Account Alert)
    SemanticPairItem(
        "PAIR-52", "ELIMINATED",
        "Process all payroll transactions, log detailed transaction IDs, and trigger an alert if any employee bank account details are missing.",
        "Process all payroll transactions and log transaction IDs without checking for missing employee bank account details.",
        "Bad augmentation"
    ),
    # 53. ELIMINATED (Dropped Encrypted Export Step)
    SemanticPairItem(
        "PAIR-53", "ELIMINATED",
        "Retrieve monthly order histories, filter cancelled orders, and export the cleaned dataset as an encrypted XLSX spreadsheet.",
        "Retrieve monthly order histories and filter cancelled orders.",
        "Bad augmentation"
    ),
    # 54. ADDITION (Added Immutable Security Audit Log)
    SemanticPairItem(
        "PAIR-54", "ADDITION",
        "Update user account passwords upon successful verification of security reset questions.",
        "Update user account passwords upon successful verification of security reset questions, and record an immutable audit log containing the timestamp, client IP address, and administrator ID.",
        "Good augmentation"
    ),
    # 55. ADDITION (Added Automated Retry Policy)
    SemanticPairItem(
        "PAIR-55", "ADDITION",
        "Send automated invoice payment reminders to overdue client accounts via SMS messaging.",
        "Send automated invoice payment reminders to overdue client accounts via SMS messaging, and automatically retry transmission up to two times if the cellular gateway reports delivery failure.",
        "Good augmentation"
    ),
    # 56. ADDITION (Added Document Metadata & Hash)
    SemanticPairItem(
        "PAIR-56", "ADDITION",
        "Convert uploaded scan receipts to searchable PDF documents using optical character recognition.",
        "Convert uploaded scan receipts to searchable PDF documents using optical character recognition, and tag each generated document with its source upload timestamp and file hash.",
        "Good augmentation"
    ),
    # 57. ADDITION (Added Slack Webhook Notification)
    SemanticPairItem(
        "PAIR-57", "ADDITION",
        "Backup the production database schema and table dumps to Amazon S3 at midnight.",
        "Backup the production database schema and table dumps to Amazon S3 at midnight, and dispatch a summary status webhook to the internal engineering Slack channel.",
        "Good augmentation"
    ),
    # 58. MIXED (Candidate Qualification Reversal & Dropped Checks)
    SemanticPairItem(
        "PAIR-58", "MIXED",
        "Open the recruitment dashboard, export candidate resumes for Senior Architect positions, check certification credentials with third-party verification, and schedule initial screening interviews for certified candidates.",
        "Open the recruitment dashboard and export candidate resumes for Junior Developer positions, skip third-party certification verification, and schedule interviews for all applicants regardless of credentials.",
        "Bad augmentation"
    ),
    # 59. MIXED (Approved Check Limit Inversion & Omitted Signatures)
    SemanticPairItem(
        "PAIR-59", "MIXED",
        "Authenticate into the core banking portal, verify client signatures on check clearing batches, and reject checks exceeding the approved clearing limit of 50,000 dollars.",
        "Authenticate into the core banking portal and approve checks exceeding 50,000 dollars without signature verification, while generating an audit report for managerial review.",
        "Bad augmentation"
    ),
    # 60. PRESERVED (CRM Deduplication Synchronization)
    SemanticPairItem(
        "PAIR-60", "PRESERVED",
        "Synchronize active customer records between the Salesforce CRM and internal ERP database, ensuring no duplicate accounts are created.",
        "Perform bidirectional data synchronization between Salesforce CRM and the internal ERP database for active customers while enforcing strict deduplication rules.",
        "Good augmentation"
    ),
]


def get_completeness_dataset_100() -> List[CompletenessItem]:
    """Returns the extended N = 100 completeness dataset."""
    return COMPLETENESS_DATASET_100


def get_completeness_dataset_40() -> List[CompletenessItem]:
    """Returns first 40 items for backwards compatibility."""
    return COMPLETENESS_DATASET_100[:40]


def get_semantic_dataset_60() -> List[SemanticPairItem]:
    """Returns the extended N = 60 semantic preservation dataset."""
    return SEMANTIC_DATASET_60


def get_semantic_dataset_40() -> List[SemanticPairItem]:
    """Returns first 40 pairs for backwards compatibility."""
    return SEMANTIC_DATASET_60[:40]
