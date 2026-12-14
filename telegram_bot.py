import asyncio
import logging
import os
from datetime import datetime, time
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

import pandas as pd

from finmodeling.helpers import find_current_price, find_previous_price
from finmodeling.plots import plot_portfolio_history_by_ticker, plot_portfolio_history_total, plot_portfolio_performance, plot_prices_with_purchase_markers, show_portfolio_as_image

logging.basicConfig(level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

load_dotenv() # We should import .env before the database (there is connection to db based on ENVs)

from telegram import Update
from telegram.error import NetworkError
from telegram.ext import Application, CommandHandler, MessageHandler, ConversationHandler, filters, ContextTypes

from finmodeling.calendar import is_first_friday
from finmodeling.database import bank_get_all, create_bank_table, initialize_portfolio, retrieve_admins
from finmodeling.management import calculate_aggregate_performance, calculate_performance, compute_portfolio_history, \
    build_purchase_events
from finmodeling.transactions import add_transaction_start, ticker_received, quantity_received, \
    purchase_date_received, purchase_price_received, final_confirmation, bank_deduct_response, \
    remove_transaction_start, remove_ticker_received, remove_date_received, remove_confirmation
from finmodeling.bank import (
    deposit_start, deposit_ticker_received, deposit_amount_received,
    DEPOSIT_TICKER, DEPOSIT_AMOUNT
)

# Define states
TICKER, CONFIRM_TICKER, QUANTITY, PURCHASE_DATE, PURCHASE_PRICE, CONFIRMATION = range(6)
REMOVE_TICKER, REMOVE_DATE, REMOVE_CONFIRMATION = range(6, 9)
BANK_DEDUCT = 9

ADMIN_IDS = retrieve_admins()
FRACTIONABLE_ASSETS = ["VOO"]

# Automatic month summary: sent at 06:00 Chicago time on the first Friday of each month.
SUMMARY_TIMEZONE = ZoneInfo("America/Chicago")
SUMMARY_TIME = time(hour=6, minute=0, tzinfo=SUMMARY_TIMEZONE)
PTB_FRIDAY = 5  # JobQueue.run_daily days: Sunday == 0 ... Saturday == 6


def read_summary_chat_id() -> int | None:
    """Chat that receives the automatic month summary (your Telegram user ID for a DM)."""
    raw = os.getenv("SUMMARY_CHAT_ID")
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        logger.error(f"SUMMARY_CHAT_ID must be an integer, got {raw!r}")
        return None

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.message

    response = (
        f"Hello, Mr. {message.from_user.full_name if message.from_user else 'N/A'}! "
        f"I would like to help you with your portfolio management."
    )

    await context.bot.send_message(chat_id=update.effective_chat.id, text=response)


async def portfolio(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    uid = update.effective_user.id
    filenames = [f"portfolio_{uid}.png", f"portfolio_perf_{uid}.png"]

    portfolio_df = await asyncio.to_thread(initialize_portfolio)
    try:
        # We wrap with try-except because it is an external API
        portfolio_perf = await calculate_performance(portfolio_df)
    except RuntimeError as e:
        logger.error(f"Error occurred while calculating portfolio performance: {e}")
        await update.message.reply_text("Failed to calculate portfolio performance.")
        return

    aggr_performance = await asyncio.to_thread(calculate_aggregate_performance, portfolio_perf)

    try:
        await asyncio.gather(
            asyncio.to_thread(show_portfolio_as_image, portfolio_perf, filenames[0]),
            asyncio.to_thread(plot_portfolio_performance, aggr_performance, filenames[1]),
        )

        for path in filenames:
            with open(path, 'rb') as f:
                await context.bot.send_photo(chat_id=update.effective_chat.id, photo=f)
    finally:
        for path in filenames:
            if os.path.exists(path):
                os.remove(path)


async def build_bank_message(user_id: int) -> str:
    """Build the HTML bank-balances message for a user."""
    rows = await asyncio.to_thread(bank_get_all, user_id)

    if not rows:
        return "Your bank is empty. Use /deposit to add funds."

    lines = ["<b>Bank balances:</b>\n"]

    # Spawning all threads without awaiting them
    tasks = [asyncio.to_thread(find_current_price, ticker) for ticker, balance, _ in rows]
    # Grab all results at once, handling exceptions
    prices = await asyncio.gather(*tasks, return_exceptions=True)
    
    for (ticker, balance, _), current_price in zip(rows, prices):
        if isinstance(current_price, Exception):
            logger.error(f"Could not get the current price for {ticker}: {current_price}")
            lines.append(f"<b>{ticker}</b>: ${balance:.2f} (price unavailable)")
            continue

        if balance < 0:
            lines.append(
                f"<b>{ticker}</b>: ${balance:.2f} | Price: ${current_price:.2f} "
                f"→ wait for positive balance"
            )
            continue

        if ticker in FRACTIONABLE_ASSETS:
            shares = round(balance / current_price, 2)
            lines.append(
                f"<b>{ticker}</b>: ${balance:.2f} | Price: ${current_price:.2f} "
                f"→ buy {shares} share(s)"
            )
        else:
            whole_shares = int(balance // current_price)
            remainder = round(balance - whole_shares * current_price, 2)
            lines.append(
                f"<b>{ticker}</b>: ${balance:.2f} | Price: ${current_price:.2f} "
                f"→ buy {whole_shares} share(s), ${remainder:.2f} remaining"
            )

    return "\n".join(lines)


async def bank_show(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = await build_bank_message(update.effective_user.id)
    await update.message.reply_text(message, parse_mode='HTML')


async def build_month_summary(user_id: int) -> list[str]:
    """Build the HTML messages that make up the month summary for a user."""
    try:
        current_price = await asyncio.to_thread(find_current_price, "VOO")
        previous_price = await asyncio.to_thread(find_previous_price, "VOO")
    except Exception as e:
        logger.error(f"Could not fetch the info for VOO: {e}", exc_info=True)
        return ["Failed to retrieve price data for VOO."]

    percentage_change = round(((current_price - previous_price) / previous_price) * 100, 2)

    summary_message = (
        f"Hello, Boss. It is time to make another deposit.\n"
        f"\nFor your information, VOO rose {percentage_change:.2f}%."
    )

    # Since bank exists for the monthly purchases, let's just use it
    # in the monthly summary, and not create something new.
    return [summary_message, await build_bank_message(user_id)]


async def month_summary(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text("Fetching data... Please wait.")

    for message in await build_month_summary(update.effective_user.id):
        await update.message.reply_text(message, parse_mode='HTML')


async def scheduled_month_summary(context: ContextTypes.DEFAULT_TYPE) -> None:
    """Daily Friday job: send the month summary if today is the first Friday of the month."""
    today = datetime.now(SUMMARY_TIMEZONE).date()
    if not is_first_friday(today):
        return

    chat_id = context.job.chat_id
    logger.info(f"Sending automatic month summary to chat {chat_id}")
    # In a private chat the chat ID equals the user ID, so the bank lookup uses it too.
    for message in await build_month_summary(chat_id):
        await context.bot.send_message(chat_id=chat_id, text=message, parse_mode='HTML')


async def history(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    uid = update.effective_user.id
    filenames = [
        f"portfolio_history_total_{uid}.png",
        f"portfolio_history_by_ticker_{uid}.png",
        f"portfolio_prices_with_buys_{uid}.png",
        f"portfolio_prices_with_buys2_{uid}.png",
    ]

    portfolio_df = await asyncio.to_thread(initialize_portfolio)
    portfolio_df['purchase_date'] = pd.to_datetime(portfolio_df['purchase_date']).dt.tz_localize(None)

    # We wrap with try-except because it is an external API
    try:
        prices_df, holdings_df, total_value = await asyncio.to_thread(
            compute_portfolio_history,
            portfolio_df,
        )
    except Exception as e:
        logger.error(f"Could not fetch portfolio history: {e}", exc_info=True)
        await context.bot.send_message(chat_id=update.effective_chat.id, text="I am sorry, I could not fetch the portfolio history.")
        return

    events_by_date, events_per_ticker = build_purchase_events(portfolio_df, prices_df.index)

    try:
        await asyncio.gather(
            asyncio.to_thread(plot_portfolio_history_total, total_value, filenames[0], events_by_date=events_by_date),
            asyncio.to_thread(plot_portfolio_history_by_ticker, holdings_df, prices_df, filenames[1], events_per_ticker=events_per_ticker),
            asyncio.to_thread(plot_prices_with_purchase_markers, prices_df, events_per_ticker, filenames[2], normalize=False),
            asyncio.to_thread(plot_prices_with_purchase_markers, prices_df, events_per_ticker, filenames[3], normalize=True),
        )

        for path in filenames:
            with open(path, 'rb') as f:
                await context.bot.send_photo(chat_id=update.effective_chat.id, photo=f)
    finally:
        for path in filenames:
            if os.path.exists(path):
                os.remove(path)


async def abort_conversation(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    await update.message.reply_text("Operation aborted. If you need help or wish to perform "
                                    "another operation, just let me know.")
    return ConversationHandler.END


def main():
    create_bank_table()

    application = Application.builder().token(os.getenv('TELEGRAM_API')).build()

    add_transaction_conv_handler = ConversationHandler(
        entry_points=[CommandHandler('add_transaction', add_transaction_start, filters=filters.User(user_id=ADMIN_IDS))],
        states={
            TICKER: [MessageHandler(filters.TEXT & ~filters.COMMAND, ticker_received)],
            QUANTITY: [MessageHandler(filters.TEXT & ~filters.COMMAND, quantity_received)],
            PURCHASE_DATE: [MessageHandler(filters.TEXT & ~filters.COMMAND, purchase_date_received)],
            PURCHASE_PRICE: [MessageHandler(filters.TEXT & ~filters.COMMAND, purchase_price_received)],
            CONFIRMATION: [MessageHandler(filters.TEXT & ~filters.COMMAND, final_confirmation)],
            BANK_DEDUCT: [MessageHandler(filters.TEXT & ~filters.COMMAND, bank_deduct_response)],
        },
        fallbacks=[
            CommandHandler('abort', abort_conversation),
        ],
    )

    remove_transaction_conv_handler = ConversationHandler(
        entry_points=[CommandHandler('remove_transaction', remove_transaction_start, filters=filters.User(user_id=ADMIN_IDS))],
        states={
            REMOVE_TICKER: [MessageHandler(filters.TEXT & ~filters.COMMAND, remove_ticker_received)],
            REMOVE_DATE: [MessageHandler(filters.TEXT & ~filters.COMMAND, remove_date_received)],
            REMOVE_CONFIRMATION: [MessageHandler(filters.TEXT & ~filters.COMMAND, remove_confirmation)]
        },
        fallbacks=[CommandHandler('abort', abort_conversation)],
    )

    deposit_conv_handler = ConversationHandler(
        entry_points=[CommandHandler('deposit', deposit_start, filters=filters.User(user_id=ADMIN_IDS))],
        states={
            DEPOSIT_TICKER: [MessageHandler(filters.TEXT & ~filters.COMMAND, deposit_ticker_received)],
            DEPOSIT_AMOUNT: [MessageHandler(filters.TEXT & ~filters.COMMAND, deposit_amount_received)],
        },
        fallbacks=[CommandHandler('abort', abort_conversation)],
    )

    # Add handlers to the application
    application.add_handler(add_transaction_conv_handler)
    application.add_handler(remove_transaction_conv_handler)
    application.add_handler(deposit_conv_handler)
    application.add_handler(CommandHandler("bank", bank_show, filters=filters.User(user_id=ADMIN_IDS)))
    application.add_handler(CommandHandler("start", start, filters=filters.User(user_id=ADMIN_IDS)))
    application.add_handler(CommandHandler("portfolio", portfolio, filters=filters.User(user_id=ADMIN_IDS)))
    application.add_handler(CommandHandler("month_summary", month_summary, filters=filters.User(user_id=ADMIN_IDS)))
    application.add_handler(CommandHandler("history", history, filters=filters.User(user_id=ADMIN_IDS)))

    summary_chat_id = read_summary_chat_id()
    if summary_chat_id is None:
        logger.warning("SUMMARY_CHAT_ID is not set; the automatic month summary is disabled.")
    elif application.job_queue is None:
        logger.error("JobQueue is unavailable (install python-telegram-bot[job-queue]); "
                     "the automatic month summary is disabled.")
    else:
        application.job_queue.run_daily(
            scheduled_month_summary,
            time=SUMMARY_TIME,
            days=(PTB_FRIDAY,),
            chat_id=summary_chat_id,
            name="first_friday_month_summary",
        )
        logger.info(f"Automatic month summary scheduled: first Friday of each month at {SUMMARY_TIME:%H:%M} {SUMMARY_TIMEZONE.key}")

    async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
        if isinstance(context.error, NetworkError):
            logger.warning(f"Transient network error (retrying): {context.error}")
            return
        logger.error("Unexpected error", exc_info=context.error)

    application.add_error_handler(error_handler)

    logger.info("Bot is up!")
    application.run_polling()


if __name__ == '__main__':
    main()
