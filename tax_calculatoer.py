income = float(input("Enter annual income: "))
tax = 0.0

if income <= 300000:
    tax = 0
elif income <= 700000:
    tax = (income - 300000) * 0.05
elif income <= 1000000:
    tax = (400000 * 0.05) + (income - 700000) * 0.10
elif income <= 1500000:
    tax = (400000 * 0.05) + (300000 * 0.10) + (income - 1000000) * 0.15
else:
    tax = (400000 * 0.05) + (300000 * 0.10) + (500000 * 0.15) + (income - 1500000) * 0.30

print(f"Total tax payable: ₹{tax:,.2f}")
