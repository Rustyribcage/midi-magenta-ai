def main():
    print("Guitar Lesson Invoice Calculator")
    print("--------------------------------")
    try:
        num_30 = int(input("How many 30-minute lessons? "))
        num_45 = int(input("How many 45-minute lessons? "))
        num_60 = int(input("How many 60-minute lessons? "))
    except ValueError:
        print("Please enter valid integers for each lesson type.")
        return

    # Calculate total minutes
    total_minutes = num_30 * 30 + num_45 * 45 + num_60 * 60
    total_hours = total_minutes / 60

    # Your hourly rate
    hourly_rate = 48.00
    total_pay = total_hours * hourly_rate

    print("\nSummary:")
    print(f"  30-minute lessons: {num_30}")
    print(f"  45-minute lessons: {num_45}")
    print(f"  60-minute lessons: {num_60}")
    print(f"  Total teaching time: {total_minutes} minutes ({total_hours:.2f} hours)")
    print(f"  Total pay: ${total_pay:.2f} USD")

if __name__ == "__main__":
    main()