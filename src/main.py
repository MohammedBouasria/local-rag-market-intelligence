from pipeline import run_pipeline

if __name__ == "__main__":

    query = input("Enter your question: ").strip()

    if query:
        run_pipeline(query)
    else:
        print("Please enter a valid question.")