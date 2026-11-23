fruits = ["apple", "banana", "cherry"]
for fruit in fruits:
    print("Fruit:", fruit)

for i in range(3):
    print("Number:", i)

count = 1
while count <= 3:
    if count == 2:
        count += 1
        continue
    print("Count:", count)
    count += 1
print("Done!")
