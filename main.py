from agent import run_agent


def main() -> None:
    print("-" * 50)
    print("Text-to-SQL Agent")
    print("Type 'help' for examples or 'quit' to exit.")
    print("-" * 50)

    while True:
        question = input("\nQuestion: ").strip()

        if question.lower() == "help":
            print("""
        Example Questions

        - What is the thrust of Falcon 9?
        - Which of our rockets is reusable?
        - What is the thrust of the rocket we use for crewed missions?
        - what is the crew capacity of falcon 9?
        - How many missions have flown on reusable rockets?
        - "Compare Falcon Heavy and Starship. Which has higher thrust, and how many successful missions has each flown?"
        """)
            continue

        if question.lower() in {"quit", "exit", "q"}:
            print("Goodbye!")
            break

        if not question:
            continue

        try:
            answer = run_agent(question)

            print("\n" + "-" * 50)
            print("FINAL ANSWER")
            print("-" * 50)
            print(answer)

        except Exception as error:
            print(f"\nAgent error: {error}")


if __name__ == "__main__":
    main()