# RPA Function Standardization Guide

All generated RPA functions must adhere to the following specification:

## 1. Structure
```python
from datetime import date
from robot.api.deco import keyword  # or custom keyword decorator

@keyword("<keyword_name>")
def <function_name>(<parameters>) -> <return_type>:
    """
    Generated Date: <YYYY-MM-DD>
    Functionality: <Clear summary of the function purpose and behavior>
    
    Args:
        <parameter>: <description>
        
    Returns:
        <description of return value>
    """
    <function_body>
```

## 2. Requirements
- **Decorator**: Must include `@keyword("<name>")` matching the function's automation capability.
- **Docstring**: Must include generation date (ISO-8601 format: YYYY-MM-DD) and a detailed description of the function's functionality and arguments.
- **Type Annotations**: Function arguments and return types must be explicitly typed.
- **Syntax**: Must be valid, parseable Python code (`ast.parse` compliant).
- **Self-Contained & Robust**: Implement standard exception handling and parameter validations.
