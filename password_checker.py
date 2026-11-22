password = input("Enter a password to test: ")

has_length = len(password) >= 8
has_number = any(char.isdigit() for char in password)
has_upper = any(char.isupper() for char in password)

if has_length and has_number and has_upper:
    print("Strong password! Ready to use.")
elif has_length and (has_number or has_upper):
    print("Medium password. Add an uppercase letter and a number to make it strong.")
elif has_length:
    print("Weak password. Include at least one number and one uppercase letter.")
else:
    print("Too short! Password must be at least 8 characters long.")
