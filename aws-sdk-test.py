import boto3

session = boto3.Session()

credentials = session.get_credentials()

print("Profile:", session.profile_name)
print("Region:", session.region_name)
print("Access Key:", credentials.access_key)
print("Token:", credentials.token)