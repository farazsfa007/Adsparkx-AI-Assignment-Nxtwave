# Developer API Integration Guide
## Authentication Failures (401 Unauthorized)
If your production API calls return HTTP status code 401, verify that you are passing the correct Bearer Token header format:
`Authorization: Bearer <YOUR_TOKEN>`
Ensure that your environment variables do not include trailing white spaces.

## Internal Server Errors (500)
A 500 error typically points to a database connection timeout or payload formatting issue. Ensure your payload content matches standard JSON objects.