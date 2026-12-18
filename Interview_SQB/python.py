# for loop
transaction = [100, 200, 300, 400, 500,9000]
for t in transaction:
    if t > 5000:
        print ("Suspicious transaction]")
    else:
        print("normal transaction")
print(transaction[5])

transactions = [100, 200, 300, 400, 500, 9000]

for transaction in transactions:
    if transaction > 5000:
        status = "Suspicious transaction"
    else:
        status = "Normal transaction"

    print(transaction, "-", status)

if transaction>5000:
    print(transaction)

x = "  artificial intelligence  "
print(x.strip)
x = x.strip()
x=x.upper()
print(len(x))

